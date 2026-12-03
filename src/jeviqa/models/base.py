"""Shared base for all IQA models: tasks, bin centres, per-task temperatures, (trainable-only) checkpoints.

Contract used by the generic trainer / evaluator:
    forward(inputs, **model_kwargs) -> {task: logits over K rating bins (B, K)}   (eval / jev training)
                                     or {task: raw scalar score (B,)}             (regression)
                                     or {"lm_loss": tensor}                       (qalign training, lm_labels given)
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

TRAINABLE_FILE = "trainable.pt"
CONFIG_FILE = "config.yaml"
CALIB_FILE = "calibration.json"


class IQAModel(nn.Module):
    method = "base"

    def __init__(self, cfg: DictConfig, num_bins: int = 5):
        super().__init__()
        self.cfg = cfg
        self.tasks = list(cfg.tasks)
        self.register_buffer("centers", torch.arange(1, num_bins + 1, dtype=torch.float32), persistent=False)
        self.register_buffer("temps", torch.ones(len(self.tasks)))

    @property
    def processor(self):
        return self.backbone.processor

    # ------------------------------------------------------------------ outputs
    @torch.no_grad()
    def predict(self, inputs: dict, calibrated: bool = True) -> dict[str, dict]:
        logits = self.forward(inputs)
        out = {}
        for i, t in enumerate(self.tasks):
            T = self.temps[i] if calibrated else 1.0
            p = F.softmax(logits[t].float() / T, -1)
            mu = (p * self.centers).sum(-1)
            var = (p * (self.centers - mu.unsqueeze(-1)) ** 2).sum(-1)
            out[t] = {"probs": p, "score": mu, "std": var.sqrt(),
                      "entropy": -(p * p.clamp_min(1e-12).log()).sum(-1)}
        return out

    def temperatures(self) -> dict[str, float]:
        return {t: float(self.temps[i]) for i, t in enumerate(self.tasks)}

    def set_temperatures(self, temps: dict[str, float]) -> None:
        for i, t in enumerate(self.tasks):
            if t in temps:
                self.temps[i] = float(temps[t])

    def num_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    # ------------------------------------------------------------------ checkpointing
    def _always_saved(self, key: str) -> bool:
        return key == "temps"

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        names = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if k in names or self._always_saved(k)}

    def save(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(self.trainable_state_dict(), out / TRAINABLE_FILE)
        OmegaConf.save(self.cfg, out / CONFIG_FILE, resolve=True)

    def load_trainable(self, path: str | Path) -> None:
        sd = torch.load(path, map_location="cpu", weights_only=True)
        missing, unexpected = self.load_state_dict(sd, strict=False)
        if unexpected:
            raise RuntimeError(f"unexpected keys in checkpoint: {unexpected[:5]} ...")
        expected = set(self.trainable_state_dict())
        miss = [k for k in missing if k in expected]
        if miss:
            raise RuntimeError(f"checkpoint misses trainable keys: {miss[:5]} ...")
