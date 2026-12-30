"""Training objective: soft-label KL + batch PLCC + uncertainty-aware fidelity ranking loss."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def plcc_loss(pred: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    if pred.numel() < 3:
        return pred.sum() * 0.0
    p = pred - pred.mean()
    t = y - y.mean()
    r = (p * t).sum() / (p.norm() * t.norm() + eps)
    return 1.0 - r


def fidelity_rank_loss(mu: torch.Tensor, var: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Thurstone-style pairwise probability with the head's own predictive variance (LIQE/UNIQUE fidelity loss)."""
    n = mu.numel()
    if n < 2:
        return mu.sum() * 0.0
    diff = mu.unsqueeze(1) - mu.unsqueeze(0)
    scale = (var.unsqueeze(1) + var.unsqueeze(0) + 1e-4).sqrt()
    p = 0.5 * (1.0 + torch.erf(diff / scale / math.sqrt(2.0)))
    g = (torch.sign(y.unsqueeze(1) - y.unsqueeze(0)) + 1.0) / 2.0
    f = 1.0 - (p * g + eps).sqrt() - ((1 - p) * (1 - g) + eps).sqrt()
    off = ~torch.eye(n, dtype=torch.bool, device=mu.device)
    return f[off].mean()


class JevLoss(nn.Module):
    def __init__(self, tasks, num_bins: int = 5, w_kl: float = 1.0, w_plcc: float = 0.5, w_rank: float = 0.5,
                 task_weights: dict | None = None):
        super().__init__()
        self.tasks = list(tasks)
        self.w_kl, self.w_plcc, self.w_rank = w_kl, w_plcc, w_rank
        self.task_weights = {t: float((task_weights or {}).get(t, 1.0)) for t in self.tasks}
        self.register_buffer("centers", torch.arange(1, num_bins + 1, dtype=torch.float32), persistent=False)

    def forward(self, logits: dict[str, torch.Tensor], targets: dict[str, torch.Tensor]):
        total = 0.0
        logs: dict[str, float] = {}
        for ti, t in enumerate(self.tasks):
            z = logits[t].float()
            m = targets["mask"][:, ti]
            if not bool(m.any()):
                total = total + z.sum() * 0.0  # keep graph for DDP
                continue
            lp = F.log_softmax(z[m], -1)
            soft = targets["soft"][m, ti].float()
            y = targets["mos"][m, ti].float()
            p = lp.exp()
            mu = (p * self.centers).sum(-1)
            var = (p * (self.centers - mu.unsqueeze(-1)) ** 2).sum(-1)
            kl = (soft * (soft.clamp_min(1e-12).log() - lp)).sum(-1).mean()
            lpl = plcc_loss(mu, y)
            lrk = fidelity_rank_loss(mu, var, y)
            lt = self.w_kl * kl + self.w_plcc * lpl + self.w_rank * lrk
            total = total + self.task_weights[t] * lt
            logs.update({f"{t}/kl": kl.item(), f"{t}/plcc": lpl.item(), f"{t}/rank": lrk.item()})
        if not torch.is_tensor(total):
            total = torch.zeros((), device=next(iter(logits.values())).device, requires_grad=True)
        logs["loss"] = float(total.detach())
        return total, logs


class RegressionLoss(nn.Module):
    """Point loss (MSE | L1) between a score and the MOS (on the [1, K] scale), masked per task.

    regression: preds are scalars (B,).  dist: preds are logits (B, K) -> score = sum_j j * softmax(z)_j
    (only the expected value is supervised; the shape of the distribution is free).
    """

    def __init__(self, tasks, kind: str = "mse", num_bins: int = 5):
        super().__init__()
        if kind not in ("mse", "l1"):
            raise ValueError(f"loss must be mse | l1, got {kind}")
        self.tasks, self.kind = list(tasks), kind
        self.register_buffer("centers", torch.arange(1, num_bins + 1, dtype=torch.float32), persistent=False)

    def score(self, z: torch.Tensor) -> torch.Tensor:
        return z if z.dim() == 1 else (F.softmax(z, -1) * self.centers).sum(-1)

    def forward(self, preds: dict[str, torch.Tensor], targets: dict[str, torch.Tensor]):
        total = 0.0
        logs: dict[str, float] = {}
        fn = F.mse_loss if self.kind == "mse" else F.l1_loss
        for ti, t in enumerate(self.tasks):
            z = preds[t].float()
            m = targets["mask"][:, ti]
            if not bool(m.any()):
                total = total + z.sum() * 0.0  # keep graph for DDP
                continue
            lt = fn(self.score(z[m]), targets["mos"][m, ti].float())
            total = total + lt
            logs[f"{t}/{self.kind}"] = lt.item()
        if not torch.is_tensor(total):
            total = torch.zeros((), device=next(iter(preds.values())).device, requires_grad=True)
        logs["loss"] = float(total.detach())
        return total, logs


class EvidenceLoss(nn.Module):
    """evidence: MSE(final score) + w_image * MSE(image-only score), both against the overall MOS."""

    def __init__(self, tasks, w_image: float = 0.5):
        super().__init__()
        self.tasks, self.w_image, self.mse = list(tasks), w_image, RegressionLoss(tasks, "mse")

    def forward(self, preds: dict[str, torch.Tensor], targets: dict[str, torch.Tensor]):
        final, logs = self.mse(preds, targets)
        image, image_logs = self.mse({t: preds[f"{t}__image"] for t in self.tasks}, targets)
        total = final + self.w_image * image
        logs.update({k.replace("/", "/image_"): v for k, v in image_logs.items() if k != "loss"})
        for t in self.tasks:
            logs[f"{t}/abs_delta"] = float((preds[t] - preds[f"{t}__image"]).detach().abs().mean())
        logs["loss"] = float(total.detach())
        return total, logs


class LMLoss(nn.Module):
    """qalign: the model already computed next-token CE on the answer tokens."""

    def forward(self, out: dict[str, torch.Tensor], targets=None):
        loss = out["lm_loss"]
        return loss, {"loss": float(loss.detach()), "lm_ce": float(loss.detach())}
