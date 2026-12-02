"""Weights & Biases logging. Only the main process logs; everything is a no-op when disabled.

Axes:
  trainer/global_step -> train/*            (every `wandb.log_every_steps` optimizer steps)
  epoch               -> val/*, epoch/*     (epoch 0 = before training = zero-shot)
  final               -> test/*, cross/<name>/*, latency/*  (also copied to run.summary)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from omegaconf import DictConfig, OmegaConf

from ..utils.logging import get_logger

log = get_logger(__name__)


def flatten(d: dict, prefix: str = "") -> dict[str, float]:
    out = {}
    for k, v in d.items():
        key = f"{prefix}/{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(flatten(v, key))
        elif isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool):
            out[key] = float(v)
    return out


class WandbLogger:
    def __init__(self, cfg: DictConfig, run_dir: Path, is_main: bool, run_name: str, run_id: str | None = None):
        self.run = None
        self.cfg = cfg
        w = cfg.wandb
        if not is_main or not w.enabled or w.mode == "disabled":
            return
        import wandb

        self.wandb = wandb
        self.run = wandb.init(
            project=w.project, entity=w.entity, group=w.group or cfg.exp_name, name=run_name,
            tags=list(w.tags or []) + [cfg.method], notes=w.notes, mode=w.mode, dir=str(run_dir),
            config=OmegaConf.to_container(cfg, resolve=True), job_type="train",
            **({"id": run_id, "resume": "allow"} if run_id else {}),
        )
        wandb.define_metric("trainer/global_step")
        wandb.define_metric("train/*", step_metric="trainer/global_step")
        wandb.define_metric("epoch")
        for pat in ("val/*", "epoch/*"):
            wandb.define_metric(pat, step_metric="epoch")
        log.info(f"W&B run: {self.run.url}")

    @property
    def active(self) -> bool:
        return self.run is not None

    def log(self, data: dict) -> None:
        if self.run:
            self.run.log(data)

    def log_metrics(self, prefix: str, metrics: dict, extra: dict | None = None, summary: bool = False) -> None:
        if not self.run:
            return
        flat = flatten({"overall": metrics.get("overall", {}), "by_dataset": metrics.get("by_dataset", {})}, prefix)
        flat = {k.replace("/overall", ""): v for k, v in flat.items()}
        flat[f"{prefix}/score"] = float(metrics.get("score", float("nan")))
        flat.update(extra or {})
        self.run.log(flat)
        if summary:
            self.run.summary.update(flat)

    def log_summary(self, data: dict) -> None:
        if self.run:
            self.run.summary.update(flatten(data))

    def log_predictions(self, df, name: str, tasks) -> None:
        if not self.run or not self.cfg.wandb.log_predictions:
            return
        df = df.head(int(self.cfg.wandb.max_logged_predictions))
        table = self.wandb.Table(dataframe=df)
        payload = {f"predictions/{name}": table}
        for t in tasks:
            if f"{t}_pred" in df and df[f"{t}_gt"].notna().any():
                payload[f"scatter/{name}/{t}"] = self.wandb.plot.scatter(
                    table, f"{t}_gt", f"{t}_pred", title=f"{name} {t}: MOS vs prediction")
        self.run.log(payload)

    def finish(self) -> None:
        if self.run:
            self.run.finish()
            self.run = None
