"""Jev-IQA model: VLM backbone (single prefill pass) + one decision head per task."""
from __future__ import annotations

import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf

from .backbone import VLMBackbone
from .base import IQAModel
from .heads import DecisionHead


class JevIQA(IQAModel):
    method = "jev"

    def __init__(self, cfg: DictConfig, backbone: VLMBackbone | None = None):
        super().__init__(cfg, int(cfg.head.num_bins))
        self.layers = tuple(int(i) for i in cfg.model.get("feature_layers", [-1]))
        self.backbone = backbone or VLMBackbone(cfg.model)
        self.layer_logits = nn.Parameter(torch.zeros(len(self.layers))) if len(self.layers) > 1 else None
        hcfg = OmegaConf.to_container(cfg.head, resolve=True)
        self.heads = nn.ModuleDict({t: DecisionHead(self.backbone.hidden_size, **hcfg) for t in self.tasks})

    def _always_saved(self, key: str) -> bool:
        return key == "temps" or key.startswith("heads.") or key == "layer_logits"

    def features(self, inputs: dict):
        feats, mask = self.backbone(inputs, self.layers)
        if len(feats) == 1:
            return feats[0], mask
        w = torch.softmax(self.layer_logits, 0)
        return sum(wi * f.float() for wi, f in zip(w, feats)), mask

    def forward(self, inputs: dict) -> dict[str, torch.Tensor]:
        h, mask = self.features(inputs)
        return {t: self.heads[t](h, mask) for t in self.tasks}
