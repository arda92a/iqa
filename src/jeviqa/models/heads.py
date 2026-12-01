"""System-1 decision heads: pooled VLM states -> calibrated distribution over K rating bins."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

POOLINGS = ("last", "mean", "attn", "attn_last")


def masked_last(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    pos = torch.arange(h.size(1), device=h.device).unsqueeze(0).expand_as(mask)
    idx = torch.where(mask.bool(), pos, torch.full_like(pos, -1)).max(dim=1).values
    return h[torch.arange(h.size(0), device=h.device), idx]


def masked_mean(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1).to(h.dtype)
    return (h * m).sum(1) / m.sum(1).clamp_min(1.0)


class DecisionHead(nn.Module):
    """Learnable-query attention pooling (+ optional last-token state) -> MLP -> K logits.

    Calibration (per-task temperature) lives in the model, see models/base.py.
    """

    def __init__(self, in_dim: int, num_bins: int = 5, pooling: str = "attn_last", proj_dim: int = 1024,
                 hidden_dim: int = 1024, num_attn_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        if pooling not in POOLINGS:
            raise ValueError(f"pooling must be one of {POOLINGS}")
        self.pooling = pooling
        self.norm = nn.LayerNorm(in_dim)
        self.proj = nn.Linear(in_dim, proj_dim)
        if pooling in ("attn", "attn_last"):
            self.query = nn.Parameter(torch.randn(1, 1, proj_dim) * 0.02)
            self.attn = nn.MultiheadAttention(proj_dim, num_attn_heads, dropout=dropout, batch_first=True)
        feat_dim = proj_dim * (2 if pooling == "attn_last" else 1)
        self.mlp = nn.Sequential(
            nn.LayerNorm(feat_dim), nn.Linear(feat_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_bins),
        )

    def pool(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.proj(self.norm(h))
        feats = []
        if self.pooling in ("attn", "attn_last"):
            q = self.query.expand(x.size(0), -1, -1)
            pooled, _ = self.attn(q, x, x, key_padding_mask=~mask.bool(), need_weights=False)
            feats.append(pooled.squeeze(1))
        if self.pooling in ("last", "attn_last"):
            feats.append(masked_last(x, mask))
        if self.pooling == "mean":
            feats.append(masked_mean(x, mask))
        return torch.cat(feats, -1)

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.pool(h.float(), mask))


def logits_to_outputs(logits: torch.Tensor, centers: torch.Tensor, temperature: float | torch.Tensor = 1.0) -> dict:
    p = F.softmax(logits.float() / temperature, -1)
    mu = (p * centers).sum(-1)
    var = (p * (centers - mu.unsqueeze(-1)) ** 2).sum(-1)
    ent = -(p * p.clamp_min(1e-12).log()).sum(-1)
    return {"probs": p, "score": mu, "std": var.sqrt(), "entropy": ent}
