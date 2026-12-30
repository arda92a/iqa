"""Per-word evidence that the image shows what the text prompt asks for (method: evidence, Exp 5b).

evidence(w_i) = log p(w_i | image, w_<i) - log p(w_i | w_<i)        (pointwise mutual information, in nats)

Both terms come from the FROZEN pretrained VLM, computed once by scripts/prompt_evidence.py and cached as
<data_root>/processed/<dataset>/evidence/<key>.jsonl, one row per image: {id, ids: prompt token ids, img: [...], txt: [...]}.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig

from .collator import TargetBuilder, build_chat_text
from .registry import processed_dir

# Special tokens always split the text, so the prompt gets the same token ids here and in the evidence pass.
Q_TOKEN, PROMPT_START, PROMPT_END = "<|quad_end|>", "<|object_ref_start|>", "<|object_ref_end|>"
EVIDENCE_INPUTS = ("prompt_mask", "q_mask", "evidence")  # consumed by EvidenceIQA, not by the HF model


def clean_prompt(tokenizer, prompt: str, max_tokens: int) -> str:
    """Drop special-token lookalikes and cut very long prompts."""
    text = re.sub(r"<\|.*?\|>", " ", prompt or "").strip()
    ids = tokenizer(text, add_special_tokens=False).input_ids
    return text if len(ids) <= max_tokens else tokenizer.decode(ids[:max_tokens]).replace("\ufffd", "").strip()


def evidence_path(cfg: DictConfig, dataset: str) -> Path:
    key = f"{str(cfg.model.name_or_path).rstrip('/').split('/')[-1]}_px{int(cfg.model.max_pixels)}_t{int(cfg.evidence.max_prompt_tokens)}"
    return processed_dir(dataset) / "evidence" / f"{key}.jsonl"


def read_evidence(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """id -> (token ids (n,), [log p with image, log p without image] (n, 2)). A torn last line is ignored."""
    out = {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                out[r["id"]] = (np.asarray(r["ids"], np.int64),
                                np.asarray([r["img"], r["txt"]], np.float32).reshape(2, -1).T)
    return out


class EvidenceCollator:
    """[image] question [Q] prompt: [S] w1 ... wn [E] closing question -> assistant turn (last token = A).

    The LLM is causal, so the state at Q depends on the image and the question but never on the prompt."""

    def __init__(self, processor, cfg: DictConfig, targets: TargetBuilder):
        ec = cfg.evidence
        self.processor, self.cfg, self.targets = processor, cfg, targets
        self.max_tokens = int(ec.max_prompt_tokens)
        self.question, self.closing = str(ec.question), str(ec.closing)
        self.use_evidence = bool(ec.use_evidence)
        tok = processor.tokenizer
        self.special = {t: tok.convert_tokens_to_ids(t) for t in (Q_TOKEN, PROMPT_START, PROMPT_END)}
        if any(i is None or i == tok.unk_token_id for i in self.special.values()):
            raise ValueError(f"tokenizer lacks the marker tokens {list(self.special)} (Qwen-VL needed)")
        self.cache: dict[str, dict] = {}

    def text_for(self, prompt: str) -> str:
        return build_chat_text(self.processor, f"{self.question}{Q_TOKEN}\nText prompt given to the image generator: "
                                               f"{PROMPT_START}{prompt}{PROMPT_END}\n{self.closing}")

    def _lookup(self, item: dict, ids: np.ndarray) -> np.ndarray:
        d = item["dataset"]
        if d not in self.cache:
            self.cache[d] = read_evidence(evidence_path(self.cfg, d))
        row = self.cache[d].get(item["id"])
        if row is None:
            raise RuntimeError(f"no word evidence for {item['id']} in {evidence_path(self.cfg, d)}; "
                               "run: python scripts/prompt_evidence.py")
        if not np.array_equal(row[0], ids):
            raise RuntimeError(f"cached prompt tokens of {item['id']} do not match its prompt; delete the evidence cache")
        return row[1]

    def __call__(self, items: list[dict]) -> dict:
        tok = self.processor.tokenizer
        texts = [self.text_for(clean_prompt(tok, it["prompt"], self.max_tokens)) for it in items]
        enc = dict(self.processor(text=texts, images=[it["image"] for it in items], padding=True, return_tensors="pt"))
        ids = enc["input_ids"]
        q_mask = ids == self.special[Q_TOKEN]
        start, end = ids == self.special[PROMPT_START], ids == self.special[PROMPT_END]
        if not all(bool((m.sum(1) == 1).all()) for m in (q_mask, start, end)):
            raise RuntimeError("marker tokens must appear exactly once per sample")
        prompt_mask = (start.cumsum(1) > 0) & (end.cumsum(1) == 0) & ~start
        evidence = torch.zeros(*ids.shape, 2)
        if self.use_evidence:
            for b, it in enumerate(items):
                m = prompt_mask[b]
                evidence[b, m] = torch.from_numpy(self._lookup(it, ids[b, m].numpy()))
        return {"inputs": {**enc, "prompt_mask": prompt_mask, "q_mask": q_mask, "evidence": evidence},
                "targets": self.targets(items), "ids": [it["id"] for it in items],
                "datasets": [it["dataset"] for it in items]}


class CaptionCollator:
    """Batch-1 inputs of the evidence pass: "describe this image" -> the prompt as the assistant's answer."""

    ASK = "Write the text prompt that was used to generate this image."

    def __init__(self, processor, max_tokens: int):
        self.processor, self.max_tokens = processor, max_tokens

    def _append(self, enc: dict, ids: list[int]) -> dict:
        out = {}
        for k, v in dict(enc).items():
            if k in ("input_ids", "attention_mask") or (v.dim() == 2 and v.shape == enc["input_ids"].shape):
                tail = {"input_ids": ids, "attention_mask": [1] * len(ids)}.get(k, [0] * len(ids))
                v = torch.cat([v, torch.tensor([tail], dtype=v.dtype).reshape(1, -1)], 1)
            out[k] = v
        return out

    def encode(self, prompt: str, image=None) -> tuple[dict, list[int]]:
        tok = self.processor.tokenizer
        ids = tok(clean_prompt(tok, prompt, self.max_tokens), add_special_tokens=False).input_ids
        if image is None:
            text = tok.apply_chat_template([{"role": "user", "content": self.ASK}], tokenize=False, add_generation_prompt=True)
            enc = tok(text, return_tensors="pt", add_special_tokens=False)
        else:
            enc = self.processor(text=[build_chat_text(self.processor, self.ASK)], images=[image], return_tensors="pt")
        return self._append(enc, ids), ids

    def __call__(self, items: list[dict]) -> dict:
        (it,) = items
        enc, ids = self.encode(it["prompt"], it["image"])
        return {"id": it["id"], "dataset": it["dataset"], "prompt": it["prompt"], "ids": ids, "inputs": enc,
                "text_inputs": self.encode(it["prompt"])[0], "mos": next(iter(it["labels"].values()))[0]}


@torch.no_grad()
def token_logprobs(backbone, inputs: dict, ids: list[int]) -> list[float]:
    """log p of each of the last len(ids) tokens given everything before it."""
    if not ids:
        return []
    z = backbone.lm_logits(inputs, keep=len(ids) + 1)[0, :-1].float().log_softmax(-1)
    return z[torch.arange(len(ids)), torch.tensor(ids)].cpu().tolist()
