"""Speedups must not change the result: same loss and LoRA gradients with and without them."""
import numpy as np
import pytest
import torch
from PIL import Image

from jeviqa.config import load_config
from jeviqa.models import backbone as bb

TINY = "optimum-internal-testing/tiny-random-qwen2.5-vl"


def _run(monkeypatch, fast: bool):
    if not fast:
        monkeypatch.setattr(bb.VLMBackbone, "_stop_vision_backward", lambda self: None)
    cfg = load_config(["experiment=exp04_highres", f"model.name_or_path={TINY}", "model.dtype=float32",
                       "model.min_pixels=3136", "model.lora.dropout=0.0",
                       f"model.activation_budget_gb={3.0 if fast else 0}"])
    torch.manual_seed(0)
    b = bb.VLMBackbone(cfg.model)
    b.train()
    for i, (n, p) in enumerate(b.named_parameters()):
        if p.requires_grad:  # lora_B starts at 0 -> lora_A would get no gradient
            torch.nn.init.normal_(p, std=0.05, generator=torch.Generator().manual_seed(i))
    seen = {}
    vis = next(m for n, m in b.model.named_modules() if n.endswith("visual"))

    def record(_m, _a, out):  # returns None: a hook's return value would replace the output
        seen["grad"] = (out[0] if isinstance(out, tuple) else out).requires_grad

    vis.blocks[0].register_forward_hook(record)
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (224, 224, 3), dtype=np.uint8))
    msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "hi"}]}]
    x = b.processor(text=[b.processor.apply_chat_template(msg, add_generation_prompt=True)], images=[img],
                    return_tensors="pt")
    hs, _ = b(dict(x))
    loss = hs[0][:, -1].float().pow(2).sum()
    loss.backward()
    ck = [layer.gradient_checkpointing for layer in b._text_model().layers]
    return loss.item(), {n: p.grad.clone() for n, p in b.named_parameters() if p.grad is not None}, seen["grad"], ck


def test_speedups_keep_loss_and_gradients(monkeypatch):
    l1, g1, vis_fast, ck_fast = _run(monkeypatch, True)
    l0, g0, vis_slow, ck_slow = _run(monkeypatch, False)
    assert vis_fast is False and vis_slow is True
    assert not any(ck_fast) and all(ck_slow)
    assert l1 == pytest.approx(l0, rel=1e-6)
    assert g0.keys() == g1.keys() and any(g.abs().max() > 0 for g in g0.values())
    for k in g0:
        torch.testing.assert_close(g1[k], g0[k], rtol=1e-4, atol=1e-6)
