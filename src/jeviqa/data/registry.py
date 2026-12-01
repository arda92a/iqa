from __future__ import annotations

import os
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from ..utils.io import PROJECT_ROOT, data_root

DEFAULT_REGISTRY = PROJECT_ROOT / "configs" / "data" / "datasets.yaml"


def load_registry(path: str | Path | None = None) -> DictConfig:
    return OmegaConf.load(path or os.environ.get("JEVIQA_REGISTRY") or DEFAULT_REGISTRY)


def get_spec(name: str, path: str | Path | None = None) -> DictConfig:
    reg = load_registry(path)
    if name not in reg.datasets:
        raise KeyError(f"Unknown dataset '{name}'. Available: {list(reg.datasets)}")
    return reg.datasets[name]


def list_datasets(path: str | Path | None = None) -> list[str]:
    return list(load_registry(path).datasets)


def num_bins(path: str | Path | None = None) -> int:
    return int(load_registry(path).get("num_bins", 5))


def raw_dir(name: str) -> Path:
    return data_root() / "raw" / name


def processed_dir(name: str) -> Path:
    return data_root() / "processed" / name


def annotations_path(name: str) -> Path:
    return processed_dir(name) / "annotations.jsonl"


def split_path(name: str, split: str) -> Path:
    return processed_dir(name) / "splits" / f"{split}.json"
