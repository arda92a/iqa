"""Vanilla regression baseline (Deney 2): VLM last hidden state -> Linear(hidden, 1) -> scalar MOS, MSE loss.

The LM head is bypassed: one prefill pass, the final-layer hidden state of the LAST token (left padding
=> last position) goes through a single linear layer per task. Output is a raw score on the [1, 5] scale;
there is no distribution, hence no temperature / calibration metrics.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from omegaconf import DictConfig

from .backbone import VLMBackbone
from .base import IQAModel
from .heads import masked_last, masked_mean


class RegressionIQA(IQAModel):
    method = "regression"

    def __init__(self, cfg: DictConfig, backbone: VLMBackbone | None = None):
        super().__init__(cfg)
        rcfg = cfg.regression
        self.pooling = str(rcfg.get("pooling", "last"))
        if self.pooling not in ("last", "mean"):
            raise ValueError(f"regression.pooling must be last | mean, got {self.pooling}")
        self.layer = int(rcfg.get("layer", -1))
        self.backbone = backbone or VLMBackbone(cfg.model)
        self.heads = nn.ModuleDict({t: nn.Linear(self.backbone.hidden_size, 1) for t in self.tasks})
        for h in self.heads.values():  # start at the scale centre: pred = init_bias for every image
            nn.init.zeros_(h.weight)
            nn.init.constant_(h.bias, float(rcfg.get("init_bias", 3.0)))

    def _always_saved(self, key: str) -> bool:
        return key == "temps" or key.startswith("heads.")

    def forward(self, inputs: dict) -> dict[str, torch.Tensor]:
        feats, mask = self.backbone(inputs, (self.layer,))
        h = feats[0]
        pooled = masked_last(h, mask) if self.pooling == "last" else masked_mean(h, mask)
        pooled = pooled.float()
        return {t: self.heads[t](pooled).squeeze(-1) for t in self.tasks}  # (B,) raw scores

    @torch.no_grad()
    def predict(self, inputs: dict, calibrated: bool = True) -> dict[str, dict]:
        out = self.forward(inputs)
        return {t: {"score": out[t].float(), "std": torch.full_like(out[t].float(), float("nan"))}
                for t in self.tasks}
