"""VLM backbone wrapper: loads an HF VLM, applies LoRA/freezing, returns hidden states in ONE forward pass.

No text is generated and the LM head is evaluated only for the last position (logits_to_keep=1),
so the cost is a single prefill pass over (visual tokens + prompt tokens).
"""
from __future__ import annotations

import inspect
from contextlib import nullcontext

import torch
import torch.nn as nn
from omegaconf import DictConfig
from PIL import Image

from ..utils.logging import get_logger

log = get_logger(__name__)

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
VISION_KEYS = ("visual", "vision_tower", "vision_model")
PROJECTOR_KEYS = ("merger", "multi_modal_projector", "mm_projector")
BYTES_PER_TOKEN_LAYER = 256 * 1024  # activations kept by one non-checkpointed Qwen2.5-VL-7B layer (hidden 3584)
DEFAULT_LORA_REGEX = (r"^(?!.*(visual|vision_tower|vision_model)).*\."
                      r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$")


def check_pixel_limits(processor, min_pixels: int, max_pixels: int) -> None:
    """Fail loudly if the processor does not really resize to [min_pixels, max_pixels]."""
    ip = processor.image_processor
    cell = (ip.patch_size * ip.merge_size) ** 2  # pixels per visual token
    big = min(2048, 2 * int(max_pixels ** 0.5))
    for side in (ip.patch_size * ip.merge_size, big):
        grid = ip(images=[Image.new("RGB", (side, side))], return_tensors="pt")["image_grid_thw"][0]
        got, want = int(grid.prod()) * ip.patch_size ** 2, min(max(side * side, min_pixels), max_pixels)
        if got > max_pixels or got < min_pixels or abs(got - want) > 0.15 * want + cell:
            raise RuntimeError(f"processor ignores pixel limits [{min_pixels}, {max_pixels}]: "
                               f"{side}x{side} image became {got} pixels")
    log.info(f"pixel limits verified: [{min_pixels}, {max_pixels}], {big}x{big} image -> {got // cell} visual tokens")


def _load_hf_model(name: str, model_type: str, **kwargs):
    errors = []
    for cls_name in ("AutoModelForImageTextToText", "AutoModelForVision2Seq"):
        try:
            import transformers

            cls = getattr(transformers, cls_name)
            return cls.from_pretrained(name, **kwargs)
        except (AttributeError, ValueError, KeyError) as e:
            errors.append(f"{cls_name}: {e}")
    if model_type == "qwen2_5_vl":
        from transformers import Qwen2_5_VLForConditionalGeneration

        return Qwen2_5_VLForConditionalGeneration.from_pretrained(name, **kwargs)
    raise RuntimeError("Could not load VLM:\n" + "\n".join(errors))


def _hidden_size(cfg) -> int:
    for c in (getattr(cfg, "text_config", None), cfg):
        if c is not None and getattr(c, "hidden_size", None):
            return int(c.hidden_size)
    raise ValueError("cannot infer hidden size")


class VLMBackbone(nn.Module):
    def __init__(self, cfg: DictConfig):
        super().__init__()
        from transformers import AutoConfig, AutoProcessor

        self.cfg = cfg
        hf_cfg = AutoConfig.from_pretrained(cfg.name_or_path)
        self.model_type = hf_cfg.model_type
        self.dtype = DTYPES[cfg.get("dtype", "bfloat16")]
        import transformers

        major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
        kwargs = {("dtype" if (major, minor) >= (4, 56) else "torch_dtype"): self.dtype}
        if cfg.get("attn_implementation"):
            kwargs["attn_implementation"] = cfg.attn_implementation
        self.model = _load_hf_model(cfg.name_or_path, self.model_type, **kwargs)

        proc_kwargs = {}
        if "qwen" in self.model_type:
            # NOT size={...}: transformers 5 silently ignores it here and keeps the checkpoint defaults
            proc_kwargs = {"min_pixels": int(cfg.min_pixels), "max_pixels": int(cfg.max_pixels)}
        self.processor = AutoProcessor.from_pretrained(cfg.name_or_path, **proc_kwargs)
        if proc_kwargs:
            check_pixel_limits(self.processor, **proc_kwargs)
        tok = self.processor.tokenizer
        tok.padding_side = "left"  # last position == last real token for every sample
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        self.hidden_size = _hidden_size(self.model.config)
        self.num_layers = getattr(getattr(self.model.config, "text_config", self.model.config),
                                  "num_hidden_layers", None)
        params = set(inspect.signature(self.model.forward).parameters)
        self._keep_arg = next((a for a in ("logits_to_keep", "num_logits_to_keep") if a in params), None)
        self._extra_fwd = {self._keep_arg: 1} if self._keep_arg else {}
        self.is_peft = False
        self._setup_trainable(cfg)

    # ------------------------------------------------------------------ trainability
    def _setup_trainable(self, cfg: DictConfig) -> None:
        for p in self.model.parameters():
            p.requires_grad_(False)
        lora = cfg.get("lora") or {}
        if lora.get("enabled", False):
            from peft import LoraConfig, get_peft_model

            lcfg = LoraConfig(r=int(lora.r), lora_alpha=int(lora.alpha), lora_dropout=float(lora.dropout),
                              target_modules=lora.get("target_regex") or DEFAULT_LORA_REGEX, bias="none")
            self.model = get_peft_model(self.model, lcfg)
            self.is_peft = True
        for n, p in self.model.named_parameters():
            if "lora_" in n:
                continue
            is_proj = any(k in n for k in PROJECTOR_KEYS)
            is_vis = any(k in n for k in VISION_KEYS) and not is_proj
            if (cfg.get("train_projector") and is_proj) or (cfg.get("train_vision") and is_vis):
                p.data = p.data.float()  # keep optimizer states in fp32
                p.requires_grad_(True)
        if cfg.get("gradient_checkpointing") and any(p.requires_grad for p in self.model.parameters()):
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if hasattr(self.model, "enable_input_require_grads"):
                self.model.enable_input_require_grads()
            self._stop_vision_backward()
        n_tr = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        n_all = sum(p.numel() for p in self.model.parameters())
        log.info(f"backbone {self.cfg.name_or_path}: trainable {n_tr / 1e6:.2f}M / {n_all / 1e9:.2f}B params")

    def _stop_vision_backward(self) -> None:
        """Frozen vision blocks need no gradient. transformers>=5 `enable_input_require_grads` also marks the patch
        embeddings, which silently runs (and re-runs, with checkpointing) the whole vision tower's backward pass.
        A trainable merger still learns: its own parameters require grad."""
        frozen = not any(p.requires_grad for n, p in self.model.named_parameters()
                         if any(k in n for k in VISION_KEYS) and not any(k in n for k in PROJECTOR_KEYS))
        if not frozen:
            return
        for n, m in self.model.named_modules():
            if n.split(".")[-1] in VISION_KEYS and hasattr(m, "get_input_embeddings"):
                try:
                    emb = m.get_input_embeddings()
                except NotImplementedError:
                    continue
                if isinstance(emb, nn.Module):  # registered last -> runs after the require-grads hook
                    emb.register_forward_hook(lambda _m, _a, out: out.detach())

    def _set_checkpointed_layers(self, num_tokens: int) -> None:
        """Checkpoint only as many LLM layers as memory requires: small batches keep all activations (no recompute).

        Same gradients either way. A non-checkpointed layer holds ~256 KB per token (measured, 7B + LoRA r16)."""
        budget = float(self.cfg.get("activation_budget_gb") or 0) * 2**30
        tm = self._text_model()
        if not (self.training and self.cfg.get("gradient_checkpointing")) or tm is None or budget <= 0:
            return
        free = int(budget / (BYTES_PER_TOKEN_LAYER * self.hidden_size / 3584 * max(num_tokens, 1)))
        for i, layer in enumerate(tm.layers):
            if hasattr(layer, "gradient_checkpointing"):
                layer.gradient_checkpointing = i >= free

    def merge_lora(self) -> None:
        if self.is_peft:
            self.model = self.model.merge_and_unload()
            self.is_peft = False

    @property
    def hf_model(self):
        """Underlying HF model (LoRA layers active if not merged)."""
        return self.model

    # ------------------------------------------------------------------ forward
    def _autocast(self, device: torch.device):
        if device.type == "cuda" and self.dtype in (torch.bfloat16, torch.float16):
            return torch.autocast("cuda", dtype=self.dtype)
        return nullcontext()

    def lm_logits(self, inputs: dict, keep: int = 1) -> torch.Tensor:
        """LM-head logits for the last `keep` positions only: (B, keep, V)."""
        self._set_checkpointed_layers(inputs["input_ids"].numel())
        kw = dict(inputs)
        kw.update(return_dict=True, use_cache=False)
        if self._keep_arg:
            kw[self._keep_arg] = keep
        with self._autocast(inputs["input_ids"].device):
            logits = self.model(**kw).logits
        return logits[:, -keep:]

    def _text_model(self):
        """The LLM decoder stack (module with .layers / .norm / .embed_tokens), vision tower excluded."""
        cache = self.__dict__.get("_text_cache")  # plain attribute: must NOT be registered as a submodule
        if cache is None or cache[0] is not self.model:
            tm = next((m for _, m in self.model.named_modules()
                       if hasattr(m, "layers") and hasattr(m, "norm") and hasattr(m, "embed_tokens")), None)
            self.__dict__["_text_cache"] = cache = (self.model, tm)
        return cache[1]

    def forward(self, inputs: dict, layers=(-1,)):
        """Returns ([hidden_state(B, L, D) for each requested layer], attention_mask(B, L)).

        Layer indices follow HF `hidden_states` (0 = embeddings, N = final norm output, negatives allowed), but
        only the requested layers are captured via forward hooks: `output_hidden_states=True` keeps all N+1
        (B, L, D) tensors alive, which OOMs 24 GB GPUs at eval batch 16 on a 7B model.
        """
        self._set_checkpointed_layers(inputs["input_ids"].numel())
        kw = dict(inputs)
        kw.update(return_dict=True, use_cache=False, **self._extra_fwd)
        tm = self._text_model()
        n = len(tm.layers) if tm is not None else None
        idx = [i if i >= 0 else n + 1 + i for i in layers] if n is not None else None
        if idx is None or 0 in idx:  # embeddings = merged image+text inputs_embeds -> use the HF path
            kw["output_hidden_states"] = True
            with self._autocast(inputs["input_ids"].device):
                hs = self.model(**kw).hidden_states
            return [hs[i] for i in layers], inputs["attention_mask"]
        captured, hooks = {}, []

        def grab(i):
            def hook(_mod, _args, out):
                captured.setdefault(i, out[0] if isinstance(out, tuple) else out)  # first call (not GC recompute)
            return hook

        for i in set(idx):
            hooks.append((tm.norm if i == n else tm.layers[i - 1]).register_forward_hook(grab(i)))
        try:
            with self._autocast(inputs["input_ids"].device):
                self.model(**kw)
        finally:
            for h in hooks:
                h.remove()
        return [captured[i] for i in idx], inputs["attention_mask"]
