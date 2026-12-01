"""Central config system.

    configs/config.yaml                    <- merkezi config (paths, wandb, tüm varsayılanlar, `experiment:`)
      + configs/experiments/<exp>.yaml     <- deneye özel override'lar (`_base_` ile zincirlenebilir)
      + CLI dotlist override'ları           <- `train.lr=5e-5 experiment=exp00_smoke`

This module must stay import-light (no torch / transformers) so scripts can set HF_HOME etc.
via `setup_environment` BEFORE heavy libraries are imported.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CENTRAL_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"
EXPERIMENTS_DIR = PROJECT_ROOT / "configs" / "experiments"


def _load_with_bases(path: Path) -> DictConfig:
    cfg = OmegaConf.load(path)
    bases = cfg.pop("_base_", None) if isinstance(cfg, DictConfig) else None
    merged = OmegaConf.create()
    for b in ([bases] if isinstance(bases, str) else bases or []):
        merged = OmegaConf.merge(merged, _load_with_bases((path.parent / b).resolve()))
    return OmegaConf.merge(merged, cfg)


def resolve_experiment_path(exp: str) -> Path:
    p = Path(exp)
    for cand in (p, PROJECT_ROOT / p, EXPERIMENTS_DIR / p, EXPERIMENTS_DIR / f"{exp}.yaml"):
        if cand.is_file():
            return cand.resolve()
    avail = sorted(str(q.relative_to(EXPERIMENTS_DIR))[:-5] for q in EXPERIMENTS_DIR.rglob("*.yaml"))
    raise FileNotFoundError(f"experiment '{exp}' not found. Available: {avail}")


def experiment_name(path: Path) -> str:
    try:
        return str(path.relative_to(EXPERIMENTS_DIR).with_suffix(""))
    except ValueError:
        return path.stem


def apply_overrides(cfg: DictConfig, overrides: Sequence[str] | None) -> DictConfig:
    """Apply `a.b.0.c=value` overrides (list indices supported, values parsed as YAML)."""
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must be key=value, got '{item}'")
        key, raw = item.split("=", 1)
        value = OmegaConf.from_dotlist([f"v={raw}"]).v
        OmegaConf.update(cfg, key.strip(), value, merge=False, force_add=True)
    return cfg


def load_config(overrides: Sequence[str] | None = None, central: str | Path | None = None,
                experiment: str | None = None) -> DictConfig:
    overrides = list(overrides or [])
    exp_ovr = [o for o in overrides if o.split("=", 1)[0].strip() == "experiment"]
    overrides = [o for o in overrides if o not in exp_ovr]
    cfg = OmegaConf.load(Path(central) if central else CENTRAL_CONFIG)
    exp = experiment or (exp_ovr[-1].split("=", 1)[1].strip() if exp_ovr else None) or cfg.get("experiment")
    if exp:
        path = resolve_experiment_path(str(exp))
        cfg = OmegaConf.merge(cfg, _load_with_bases(path))
        cfg.experiment = experiment_name(path)
    cfg = apply_overrides(cfg, overrides)
    _resolve_paths(cfg)
    return cfg


def _abs(p: str | None, default: Path | None) -> str | None:
    if p in (None, ""):
        return str(default) if default else None
    q = Path(os.path.expanduser(str(p)))
    return str(q if q.is_absolute() else (PROJECT_ROOT / q).resolve())


def _resolve_paths(cfg: DictConfig) -> None:
    p = cfg.paths
    p.data_root = _abs(p.get("data_root"), PROJECT_ROOT / "data")
    p.output_root = _abs(p.get("output_root"), PROJECT_ROOT / "outputs")
    p.registry = _abs(p.get("registry"), PROJECT_ROOT / "configs" / "data" / "datasets.yaml")
    p.hf_home = _abs(p.get("hf_home"), None)


def setup_environment(cfg: DictConfig) -> None:
    """Export paths for library code; call before importing transformers / huggingface_hub."""
    p = cfg.paths
    os.environ["JEVIQA_DATA_ROOT"] = p.data_root
    os.environ["JEVIQA_OUTPUT_ROOT"] = p.output_root
    os.environ["JEVIQA_REGISTRY"] = p.registry
    if p.get("hf_home"):
        os.environ["HF_HOME"] = p.hf_home
    if p.get("hf_endpoint"):
        os.environ["HF_ENDPOINT"] = p.hf_endpoint
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less fragmentation / OOM  # fast Xet downloads (replaces hf_transfer)


def to_yaml(cfg: DictConfig) -> str:
    return OmegaConf.to_yaml(cfg, resolve=True)


def datasets_in_config(cfg: DictConfig) -> list[str]:
    names = []
    for key in ("train", "val", "test", "cross_eval"):
        for e in cfg.data.get(key) or []:
            if e.name not in names:
                names.append(e.name)
    return names
