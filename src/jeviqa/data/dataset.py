"""Torch dataset over unified records."""
from __future__ import annotations

import math
import random
from typing import Sequence

from PIL import Image
from torch.utils.data import Dataset

from ..utils.io import data_root, load_json, read_jsonl
from ..utils.logging import get_logger
from .registry import annotations_path, split_path

log = get_logger(__name__)


def load_records(name: str, split: str, part: str) -> list[dict]:
    """split='all' ignores `part` and returns every record of the dataset."""
    recs = read_jsonl(annotations_path(name))
    if split == "all":
        return recs
    ids = set(load_json(split_path(name, split))[part])
    return [r for r in recs if r["id"] in ids]


class IQADataset(Dataset):
    def __init__(self, entries: Sequence[dict], part: str, tasks: Sequence[str], max_samples: int | None = None,
                 seed: int = 0):
        self.tasks = list(tasks)
        self.records: list[dict] = []
        for e in entries:
            recs = load_records(e["name"], e["split"], part)
            log.info(f"  {e['name']}:{e['split']}:{part} -> {len(recs)} samples")
            self.records.extend(recs)
        if max_samples and len(self.records) > max_samples:
            rnd = random.Random(seed)
            self.records = rnd.sample(self.records, max_samples)
        self.root = data_root()

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int) -> dict:
        r = self.records[i]
        img = Image.open(self.root / r["image"]).convert("RGB")
        labels = {}
        for t in self.tasks:
            v = r.get(t)
            labels[t] = (float("nan") if v is None else float(v), r.get(f"{t}_std"))
        return {"id": r["id"], "dataset": r["dataset"], "image": img, "prompt": r.get("prompt") or "",
                "labels": labels}

    def has_labels(self, task: str) -> bool:
        return any(not math.isnan(float(r[task])) for r in self.records if r.get(task) is not None)
