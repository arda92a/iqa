"""Train/val/test split generation. Saved as processed/<ds>/splits/<strategy>_seed<k>.json."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..utils.io import save_json
from ..utils.logging import get_logger
from .registry import split_path

log = get_logger(__name__)

STRATEGIES = ("random", "official", "official_val_as_test")


def _group_key(rec: dict, group_by: str | None) -> str:
    if group_by is None:
        return rec["id"]
    return str(rec.get(group_by) or rec["id"])


def _random_partition(recs: list[dict], ratios, seed: int, group_by: str | None) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for r in recs:
        groups[_group_key(r, group_by)].append(r["id"])
    keys = sorted(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(keys)
    ratios = np.asarray(ratios, dtype=float) / np.sum(ratios)
    n_total = len(recs)
    targets = np.cumsum(ratios)[:-1] * n_total
    parts, cur, count = {"train": [], "val": [], "test": []}, 0, 0
    names = ["train", "val", "test"]
    for k in keys:
        while cur < len(targets) and count >= targets[cur]:
            cur += 1
        parts[names[cur]].extend(groups[k])
        count += len(groups[k])
    return parts


def make_split(records: list[dict], strategy: str, seed: int, ratios=(0.7, 0.1, 0.2),
               group_by: str | None = None) -> dict[str, list[str]]:
    if strategy == "random":
        return _random_partition(records, ratios, seed, group_by)
    by_off = defaultdict(list)
    for r in records:
        by_off[r.get("official_split")].append(r)
    if strategy == "official":
        train = by_off.get("train", [])
        test = by_off.get("test", [])
        if by_off.get("val"):
            val = by_off["val"]
            return {"train": [r["id"] for r in train], "val": [r["id"] for r in val], "test": [r["id"] for r in test]}
        sub = _random_partition(train, (ratios[0], ratios[1], 0.0), seed, group_by)
        return {"train": sub["train"], "val": sub["val"], "test": [r["id"] for r in test]}
    if strategy == "official_val_as_test":
        # official test labels are often hidden (NTIRE) -> official val becomes our test, val carved from train
        sub = _random_partition(by_off.get("train", []), (ratios[0], ratios[1], 0.0), seed, group_by)
        return {"train": sub["train"], "val": sub["val"], "test": [r["id"] for r in by_off.get("val", [])]}
    raise ValueError(f"unknown split strategy {strategy}; choose from {STRATEGIES}")


def make_and_save_splits(name: str, records: list[dict], strategy: str, seeds, ratios, group_by=None) -> list[str]:
    names = []
    for seed in seeds:
        split = make_split(records, strategy, int(seed), tuple(ratios), group_by)
        sname = f"{strategy}_seed{seed}"
        save_json(split, split_path(name, sname))
        log.info(f"[{name}] split {sname}: " + ", ".join(f"{k}={len(v)}" for k, v in split.items()))
        names.append(sname)
    return names
