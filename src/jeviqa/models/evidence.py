"""EvidenceIQA (method: evidence, Exp 5b): image score + prompt correction weighted by per-word visual evidence.

    s_img   = Linear(h_Q)                      Q precedes the prompt, so (causal LLM) it is a pure image score
    v_i     = [proj(h_i), evidence features of word i]
    z       = sum_i softmax(attention(v_i)) v_i
    delta   = MLP([z, proj(h_A)])              h_A: last token, has read image + prompt
    score   = s_img + delta

Both `score` and `s_img` are supervised with the overall MOS, so delta is what the prompt adds to the image alone.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from omegaconf import DictConfig

from ..data.evidence import EVIDENCE_INPUTS
from .backbone import VLMBackbone
from .base import IQAModel
from .heads import masked_last

IMAGE_SUFFIX = "__image"  # forward() also returns "<task>__image" = s_img


class EvidenceHead(nn.Module):
    def __init__(self, hidden: int, dim: int = 256, init_bias: float = 3.0):
        super().__init__()
        self.image = nn.Linear(hidden, 1)
        self.word = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, dim))
        self.answer = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, dim))
        self.evidence = nn.Sequential(nn.Linear(3, dim), nn.GELU(), nn.Linear(dim, dim))
        self.attention = nn.Sequential(nn.Linear(2 * dim, dim), nn.Tanh(), nn.Linear(dim, 1))
        self.delta = nn.Sequential(nn.Linear(3 * dim, dim), nn.GELU(), nn.Linear(dim, 1))
        nn.init.zeros_(self.image.weight)  # start: every image scores init_bias, no correction
        nn.init.constant_(self.image.bias, init_bias)
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, h, h_q, h_a, prompt_mask, evidence):
        """h (B,L,D), h_q/h_a (B,D), prompt_mask (B,L), evidence (B,L,2) -> score, s_img (B,), word weights (B,L)"""
        s_img = self.image(h_q).squeeze(-1)
        with_img, without = evidence.unbind(-1)
        feats = torch.stack([(with_img - without).clamp(-10, 10), with_img.clamp(-20, 0), without.clamp(-20, 0)], -1) / 5
        v = torch.cat([self.word(h), self.evidence(feats)], -1)
        a = self.attention(v).squeeze(-1).masked_fill(~prompt_mask, float("-inf"))
        has = prompt_mask.any(1, keepdim=True)  # empty prompt -> no words, z = 0
        w = a.masked_fill(~has, 0.0).softmax(-1) * prompt_mask
        z = (w.unsqueeze(-1) * v).sum(1)
        return s_img + self.delta(torch.cat([z, self.answer(h_a)], -1)).squeeze(-1), s_img, w


class EvidenceIQA(IQAModel):
    method = "evidence"

    def __init__(self, cfg: DictConfig, backbone: VLMBackbone | None = None):
        super().__init__(cfg)
        self.backbone = backbone or VLMBackbone(cfg.model)
        ec = cfg.evidence
        self.heads = nn.ModuleDict({t: EvidenceHead(self.backbone.hidden_size, int(ec.dim), float(ec.init_bias))
                                    for t in self.tasks})

    def _always_saved(self, key: str) -> bool:
        return key == "temps" or key.startswith("heads.")

    def forward(self, inputs: dict, return_weights: bool = False) -> dict[str, torch.Tensor]:
        prompt_mask, q_mask, evidence = (inputs[k] for k in EVIDENCE_INPUTS)
        (h,), mask = self.backbone({k: v for k, v in inputs.items() if k not in EVIDENCE_INPUTS}, (-1,))
        out = {}
        with torch.autocast(h.device.type, enabled=False):  # heads in fp32 also under accelerate's bf16
            h = h.float()
            h_q, h_a = h[q_mask], masked_last(h, mask)
            for t in self.tasks:
                out[t], out[t + IMAGE_SUFFIX], w = self.heads[t](h, h_q, h_a, prompt_mask, evidence.float())
                if return_weights:
                    out[t + "__weights"] = w
        return out

    @torch.no_grad()
    def predict(self, inputs: dict, calibrated: bool = True) -> dict[str, dict]:
        out = self.forward(inputs)
        return {t: {"score": out[t], "image_score": out[t + IMAGE_SUFFIX], "std": torch.full_like(out[t], float("nan"))}
                for t in self.tasks}
