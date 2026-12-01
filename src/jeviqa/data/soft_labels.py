"""MOS -> discrete soft-label distribution over rating bins 1..K (DeQA-style Gaussian discretisation)."""
from __future__ import annotations

import math

import numpy as np


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def gaussian_soft_label(mu: float, sigma: float, num_bins: int = 5) -> np.ndarray:
    """P(bin k) = Phi((k+.5-mu)/s) - Phi((k-.5-mu)/s), outer bins absorb the tails."""
    sigma = max(float(sigma), 1e-6)
    cdf = [0.0] + [_phi((k + 0.5 - mu) / sigma) for k in range(1, num_bins)] + [1.0]
    p = np.diff(np.asarray(cdf, dtype=np.float64))
    p = np.clip(p, 0.0, None)
    return (p / p.sum()).astype(np.float32)


def normalize_mos(x: float, lo: float, hi: float, num_bins: int = 5) -> float:
    """Linear map [lo, hi] -> [1, num_bins]."""
    if hi <= lo:
        raise ValueError(f"invalid MOS range [{lo}, {hi}]")
    return 1.0 + (num_bins - 1) * (float(x) - lo) / (hi - lo)
