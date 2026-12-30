"""Inference over a loader, metrics per task (and per dataset), temperature calibration."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from ..metrics import calibration_metrics, regression_metrics, summary_score
from ..models.calibration import fit_temperature
from ..utils.io import save_json


def to_device(x, device):
    if torch.is_tensor(x):
        return x.to(device, non_blocking=True)
    if isinstance(x, dict):
        return {k: to_device(v, device) for k, v in x.items()}
    return x


@torch.no_grad()
def run_inference(model, loader, device, desc: str = "eval") -> dict:
    """Returns raw logits, targets and meta; calibration is applied later from logits."""
    model.eval()
    tasks = model.tasks
    logits, extra = defaultdict(list), defaultdict(list)
    mos, soft, ids, dsets = [], [], [], []
    for batch in tqdm(loader, desc=desc, leave=False):
        out = model(to_device(batch["inputs"], device))
        for t in tasks:
            logits[t].append(out[t].float().cpu())
            if f"{t}__image" in out:  # evidence: image-only score, saved next to the prediction
                extra[f"{t}_image"].append(out[f"{t}__image"].float().cpu())
        mos.append(batch["targets"]["mos"])
        soft.append(batch["targets"]["soft"])
        ids += batch["ids"]
        dsets += batch["datasets"]
    return {
        "tasks": tasks,
        "logits": {t: torch.cat(v).numpy() for t, v in logits.items()},
        "mos": torch.cat(mos).numpy(),
        "soft": torch.cat(soft).numpy(),
        "ids": ids,
        "datasets": dsets,
        "extra": {k: torch.cat(v).numpy() for k, v in extra.items()},
    }


def _softmax(z, T=1.0):
    z = z / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def compute_metrics(res: dict, temperatures: dict | None = None) -> dict:
    """{'overall': {task: {...}}, 'by_dataset': {ds: {task: {...}}}, 'score': float}"""
    temperatures = temperatures or {}
    dsets = np.asarray(res["datasets"])
    out = {"overall": {}, "by_dataset": defaultdict(dict)}
    for ti, t in enumerate(res["tasks"]):
        z = res["logits"][t]
        if z.ndim == 1:  # scalar regression output: no distribution -> no calibration metrics
            y = res["mos"][:, ti]
            if np.all(np.isnan(y)):
                continue
            out["overall"][t] = regression_metrics(z, y)
            for d in np.unique(dsets):
                sel = (dsets == d) & ~np.isnan(y)
                if sel.sum() >= 3:
                    out["by_dataset"][d][t] = regression_metrics(z[sel], y[sel])
            continue
        K = z.shape[1]
        centers = np.arange(1, K + 1)
        p_raw = _softmax(z)
        p_cal = _softmax(z, temperatures.get(t, 1.0))
        y, s = res["mos"][:, ti], res["soft"][:, ti]
        if np.all(np.isnan(y)):
            continue

        def block(sel):
            # accuracy = the model's own prediction (T=1); temperature only changes calibration metrics.
            # (score under T is kept as `with_T` for reference: softmax(z/T) shifts the expected value)
            m = regression_metrics((p_raw[sel] * centers).sum(1), y[sel])
            m["calib_raw"] = calibration_metrics(p_raw[sel], y[sel], s[sel])
            if t in temperatures:
                m["calib_T"] = calibration_metrics(p_cal[sel], y[sel], s[sel])
                wt = regression_metrics((p_cal[sel] * centers).sum(1), y[sel])
                m["with_T"] = {k: wt[k] for k in ("srcc", "plcc") if k in wt}
            return m

        out["overall"][t] = block(np.ones(len(y), bool))
        for d in np.unique(dsets):
            sel = (dsets == d) & ~np.isnan(y)
            if sel.sum() >= 3:
                out["by_dataset"][d][t] = block(sel)
    out["by_dataset"] = dict(out["by_dataset"])
    out["score"] = summary_score(out["overall"])
    return out


def calibrate(res: dict) -> dict[str, float]:
    temps = {}
    for ti, t in enumerate(res["tasks"]):
        y = res["mos"][:, ti]
        sel = ~np.isnan(y)
        if res["logits"][t].ndim == 2 and sel.sum() >= 10:
            temps[t] = fit_temperature(res["logits"][t][sel], res["soft"][sel, ti])
    return temps


def save_predictions(res: dict, path: str | Path, temperatures: dict | None = None):
    temperatures = temperatures or {}
    df = pd.DataFrame({"id": res["ids"], "dataset": res["datasets"]})
    for ti, t in enumerate(res["tasks"]):
        z = res["logits"][t]
        if z.ndim == 1:
            df[f"{t}_pred"] = z
            df[f"{t}_gt"] = res["mos"][:, ti]
            if f"{t}_image" in res.get("extra", {}):
                df[f"{t}_image"] = res["extra"][f"{t}_image"]
            continue
        K = z.shape[1]
        c = np.arange(1, K + 1)
        p = _softmax(z, temperatures.get(t, 1.0))          # calibrated distribution -> std / probabilities
        mu_cal = (p * c).sum(1)
        df[f"{t}_pred"] = (_softmax(z) * c).sum(1)          # model prediction (T=1), as used for SRCC/PLCC
        df[f"{t}_std"] = np.sqrt((p * (c - mu_cal[:, None]) ** 2).sum(1))
        df[f"{t}_gt"] = res["mos"][:, ti]
        for k in range(K):
            df[f"{t}_p{k + 1}"] = p[:, k]
        for k in range(K):
            df[f"{t}_logit{k + 1}"] = z[:, k]               # raw logits: any metric can be recomputed later
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def format_metrics(m: dict) -> str:
    parts = []
    for t, v in m.get("overall", {}).items():
        if "srcc" in v:
            parts.append(f"{t}: SRCC={v['srcc']:.4f} PLCC={v['plcc']:.4f}")
    return " | ".join(parts) + f" | score={m.get('score', float('nan')):.4f}"


def save_metrics(m: dict, path) -> None:
    save_json(m, path)
