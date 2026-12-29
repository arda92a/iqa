"""IQA metrics (SRCC/PLCC/KRCC/RMSE, logistic-fitted PLCC) and calibration metrics (NLL/ECE/coverage)."""
from __future__ import annotations

import warnings

import numpy as np
from scipy import stats
from scipy.optimize import curve_fit


def _logistic4(x, b1, b2, b3, b4):
    return (b1 - b2) / (1.0 + np.exp(-(x - b3) / np.abs(b4))) + b2


def logistic_fit(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p0 = [gt.max(), gt.min(), np.mean(pred), np.std(pred) / 4 + 1e-6]
            popt, _ = curve_fit(_logistic4, pred, gt, p0=p0, maxfev=20000)
        return _logistic4(pred, *popt)
    except Exception:  # noqa: BLE001
        return pred


def regression_metrics(pred, gt) -> dict:
    pred, gt = np.asarray(pred, float), np.asarray(gt, float)
    ok = ~(np.isnan(pred) | np.isnan(gt))
    pred, gt = pred[ok], gt[ok]
    if len(gt) < 3:
        return {"n": int(len(gt))}
    fitted = logistic_fit(pred, gt)
    return {
        "n": int(len(gt)),
        "srcc": float(stats.spearmanr(pred, gt).statistic),
        "plcc": float(stats.pearsonr(pred, gt).statistic),
        "plcc_fit": float(stats.pearsonr(fitted, gt).statistic),
        "krcc": float(stats.kendalltau(pred, gt).statistic),
        "rmse": float(np.sqrt(np.mean((pred - gt) ** 2))),
    }


def calibration_metrics(probs, gt, soft=None, n_ece_bins: int = 15, alpha: float = 0.1) -> dict:
    """probs: (N, K) over bins 1..K; gt: (N,) normalised MOS in [1, K]."""
    probs, gt = np.asarray(probs, float), np.asarray(gt, float)
    ok = ~np.isnan(gt)
    probs, gt = probs[ok], gt[ok]
    if len(gt) == 0:
        return {}
    K = probs.shape[1]
    centers = np.arange(1, K + 1)
    cls = np.clip(np.rint(gt), 1, K).astype(int) - 1
    nll = float(-np.mean(np.log(probs[np.arange(len(cls)), cls] + 1e-12)))
    conf, pred_cls = probs.max(1), probs.argmax(1)
    correct = (pred_cls == cls).astype(float)
    edges = np.linspace(0, 1, n_ece_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (conf > lo) & (conf <= hi)
        if sel.any():
            ece += sel.mean() * abs(correct[sel].mean() - conf[sel].mean())
    cdf = np.cumsum(probs, 1)
    lo_idx = (cdf >= alpha / 2).argmax(1)
    hi_idx = (cdf >= 1 - alpha / 2).argmax(1)
    lower, upper = centers[lo_idx] - 0.5, centers[hi_idx] + 0.5
    mu = (probs * centers).sum(1)
    std = np.sqrt((probs * (centers - mu[:, None]) ** 2).sum(1))
    err = np.abs(mu - gt)
    out = {
        "nll_cls": nll,
        "ece": float(ece),
        "acc_cls": float(correct.mean()),
        f"coverage@{int((1 - alpha) * 100)}": float(np.mean((gt >= lower) & (gt <= upper))),
        "interval_width": float(np.mean(upper - lower)),
        "unc_err_srcc": float(stats.spearmanr(std, err).statistic) if len(gt) > 2 else float("nan"),
    }
    if soft is not None:
        soft = np.asarray(soft, float)[ok]
        out["kl_soft"] = float(np.mean(np.sum(soft * (np.log(soft + 1e-12) - np.log(probs + 1e-12)), 1)))
    return out


def summary_score(task_metrics: dict[str, dict]) -> float:
    vals = [(m["srcc"] + m["plcc"]) / 2 for m in task_metrics.values() if "srcc" in m]
    return float(np.mean(vals)) if vals else float("-inf")


def paired_bootstrap(pred_a, pred_b, gt, reps: int = 1000, seed: int = 0) -> dict[str, dict]:
    """SRCC / PLCC difference (b - a) with a 95% CI, resampling the SAME images for both predictors."""
    a, b, y = (np.asarray(v, float) for v in (pred_a, pred_b, gt))
    fns = {"srcc": lambda p, g: stats.spearmanr(p, g).statistic, "plcc": lambda p, g: stats.pearsonr(p, g).statistic}
    idx = np.random.default_rng(seed).integers(0, len(y), (reps, len(y)))
    out = {}
    for k, f in fns.items():
        d = np.array([f(b[i], y[i]) - f(a[i], y[i]) for i in idx])
        lo, hi = np.percentile(d, [2.5, 97.5])
        va, vb = float(f(a, y)), float(f(b, y))
        out[k] = {"a": va, "b": vb, "diff": vb - va, "lo": float(lo), "hi": float(hi)}
    return out
