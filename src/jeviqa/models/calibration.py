"""Post-hoc temperature scaling of decision-head distributions."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def fit_temperature(logits: np.ndarray, soft_targets: np.ndarray, max_iter: int = 200) -> float:
    """Minimise KL(soft || softmax(logits / T)) over T > 0 with LBFGS on log T."""
    z = torch.as_tensor(logits, dtype=torch.float64)
    y = torch.as_tensor(soft_targets, dtype=torch.float64)
    log_t = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        lp = F.log_softmax(z / log_t.exp(), -1)
        loss = -(y * lp).sum(-1).mean()
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp().clamp(0.05, 20.0))
