"""Pooled-hidden-state baselines that bypass the LM head (single prefill pass, one head per task).

* RegressionIQA   (method: regression, Deney 2): last-token state -> Linear | MLP -> scalar score, MSE | L1.
                  Raw score on the [1, K] scale; no distribution, hence no temperature / calibration metrics.
* DistributionIQA (method: dist, Deney 3/"Jev-style discrete probability head"):
                  last-token state -> 2-layer MLP -> K logits -> p = softmax; score = sum_j j * p_j.
                  Trained with L1 (or MSE) on the expected score only. Output logits fit the shared
                  evaluator, so temperature calibration / ECE / NLL are reported like for qalign and jev.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from omegaconf import DictConfig

from .backbone import VLMBackbone
from .base import IQAModel
from .heads import masked_last, masked_mean


def make_head(in_dim: int, out_dim: int, kind: str = "linear", hidden: int = 1024, dropout: float = 0.0,
              activation: str = "gelu") -> nn.Module:
    """linear: Linear(in, out) (plain module: keeps Exp02 checkpoint keys `heads.<t>.weight`).
    mlp: Linear(in, hidden) -> act -> dropout -> Linear(hidden, out)."""
    if kind == "linear":
        return nn.Linear(in_dim, out_dim)
    if kind == "mlp":
        act = {"gelu": nn.GELU, "relu": nn.ReLU, "silu": nn.SiLU}[activation]
        return nn.Sequential(nn.Linear(in_dim, hidden), act(), nn.Dropout(dropout), nn.Linear(hidden, out_dim))
    raise ValueError(f"head kind must be linear | mlp, got {kind}")


def last_linear(head: nn.Module) -> nn.Linear:
    return head if isinstance(head, nn.Linear) else head[-1]


class _PooledHeadIQA(IQAModel):
    """Shared: backbone -> one LLM layer -> last-token (or mean) pooling -> per-task head."""

    cfg_key = ""

    def __init__(self, cfg: DictConfig, out_dim: int, num_bins: int = 5, backbone: VLMBackbone | None = None):
        super().__init__(cfg, num_bins)
        hc = cfg[self.cfg_key]
        self.pooling = str(hc.get("pooling", "last"))
        if self.pooling not in ("last", "mean"):
            raise ValueError(f"{self.cfg_key}.pooling must be last | mean, got {self.pooling}")
        self.layer = int(hc.get("layer", -1))
        self.backbone = backbone or VLMBackbone(cfg.model)
        self.heads = nn.ModuleDict({t: make_head(self.backbone.hidden_size, out_dim, str(hc.get("head", "linear")),
                                                 int(hc.get("hidden_dim", 1024)), float(hc.get("dropout", 0.0)),
                                                 str(hc.get("activation", "gelu")))
                                    for t in self.tasks})

    def _always_saved(self, key: str) -> bool:
        return key == "temps" or key.startswith("heads.")

    def pooled(self, inputs: dict) -> torch.Tensor:
        feats, mask = self.backbone(inputs, (self.layer,))
        h = feats[0]
        return (masked_last(h, mask) if self.pooling == "last" else masked_mean(h, mask)).float()


class RegressionIQA(_PooledHeadIQA):
    method = "regression"
    cfg_key = "regression"

    def __init__(self, cfg: DictConfig, backbone: VLMBackbone | None = None):
        super().__init__(cfg, out_dim=1, backbone=backbone)
        for h in self.heads.values():  # start at the scale centre: pred = init_bias for every image
            nn.init.zeros_(last_linear(h).weight)
            nn.init.constant_(last_linear(h).bias, float(cfg.regression.get("init_bias", 3.0)))

    def forward(self, inputs: dict) -> dict[str, torch.Tensor]:
        z = self.pooled(inputs)
        return {t: self.heads[t](z).squeeze(-1) for t in self.tasks}  # (B,) raw scores

    @torch.no_grad()
    def predict(self, inputs: dict, calibrated: bool = True) -> dict[str, dict]:
        out = self.forward(inputs)
        return {t: {"score": out[t].float(), "std": torch.full_like(out[t].float(), float("nan"))}
                for t in self.tasks}


class DistributionIQA(_PooledHeadIQA):
    method = "dist"
    cfg_key = "dist"

    def __init__(self, cfg: DictConfig, backbone: VLMBackbone | None = None):
        k = int(cfg.dist.get("num_bins", 5))
        super().__init__(cfg, out_dim=k, num_bins=k, backbone=backbone)
        for h in self.heads.values():  # zero last layer -> uniform p -> score = (K+1)/2 for every image
            nn.init.zeros_(last_linear(h).weight)
            nn.init.zeros_(last_linear(h).bias)

    def forward(self, inputs: dict) -> dict[str, torch.Tensor]:
        z = self.pooled(inputs)
        return {t: self.heads[t](z) for t in self.tasks}  # (B, K) logits; predict() in base handles p / score
