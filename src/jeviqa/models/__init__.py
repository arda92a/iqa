"""Model zoo. `build_model(cfg)` / `load_model(ckpt_dir)` dispatch on `cfg.method`."""
from __future__ import annotations

from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from ..utils.io import load_json
from ..utils.logging import get_logger
from .base import CALIB_FILE, CONFIG_FILE, TRAINABLE_FILE, IQAModel

log = get_logger(__name__)
UNENFORCED_PIXELS = (3136, 12845056)


def model_class(method: str):
    if method == "jev":
        from .jev_iqa import JevIQA

        return JevIQA
    if method == "qalign":
        from .level_lm import LevelTokenIQA

        return LevelTokenIQA
    if method == "regression":
        from .regression import RegressionIQA

        return RegressionIQA
    if method == "dist":
        from .regression import DistributionIQA

        return DistributionIQA
    if method == "evidence":
        from .evidence import EvidenceIQA

        return EvidenceIQA
    raise ValueError(f"unknown method '{method}' (jev | qalign | regression | dist | evidence)")


def build_model(cfg: DictConfig, backbone=None) -> IQAModel:
    return model_class(cfg.method)(cfg, backbone=backbone)


def load_model(ckpt_dir: str | Path, merge_lora: bool = False, overrides=None) -> IQAModel:
    ckpt = Path(ckpt_dir)
    cfg = OmegaConf.load(ckpt / CONFIG_FILE)
    if "min_pixels" in cfg.model and not cfg.model.get("pixel_limits_enforced"):
        # Runs before this key existed silently used Qwen's defaults; evaluate them at the size they were trained on
        cfg.model.min_pixels, cfg.model.max_pixels = UNENFORCED_PIXELS
        cfg.model.pixel_limits_enforced = True
        log.warning(f"old checkpoint: using the pixel limits it was really trained with {UNENFORCED_PIXELS}")
    if overrides:
        from ..config import apply_overrides

        cfg = apply_overrides(cfg, overrides)
    cfg.model.gradient_checkpointing = False
    model = build_model(cfg)
    model.load_trainable(ckpt / TRAINABLE_FILE)
    if (ckpt / CALIB_FILE).exists():
        model.set_temperatures(load_json(ckpt / CALIB_FILE)["temperatures"])
    if merge_lora:
        model.backbone.merge_lora()
    log.info(f"loaded {cfg.method} checkpoint {ckpt} (temperatures={model.temperatures()})")
    return model.eval()


__all__ = ["IQAModel", "build_model", "load_model", "model_class", "CALIB_FILE", "CONFIG_FILE", "TRAINABLE_FILE"]
