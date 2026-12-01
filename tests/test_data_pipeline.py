"""End-to-end data pipeline on a synthetic dataset: prepare -> splits -> IQADataset."""
import json

import numpy as np
import pandas as pd
from PIL import Image


def test_prepare_and_split(tmp_path, monkeypatch):
    root = tmp_path / "data"
    raw = root / "raw" / "toy" / "all" / "manual__files"
    (raw / "imgs" / "sub").mkdir(parents=True)
    rows = []
    for i in range(40):
        name = f"img_{i:03d}.png"
        Image.fromarray(np.full((8, 8, 3), i, np.uint8)).save(raw / "imgs" / "sub" / name)
        rows.append({"Name": name, "Prompt": f"prompt {i % 10}", "MOS_Quality": i / 8, "STD_Quality": 0.3,
                     "Correspondence": 5 - i / 8})
    rows.append({"Name": "missing.png", "Prompt": "x", "MOS_Quality": 1, "STD_Quality": 0.1, "Correspondence": 1})
    pd.DataFrame(rows).to_csv(raw / "labels.csv", index=False)
    (raw / ".jeviqa_done").write_text("{}")
    reg = tmp_path / "reg.yaml"
    reg.write_text(
        "num_bins: 5\ndatasets:\n  toy:\n    description: toy\n    tasks: [quality, align]\n"
        "    sources: {}\n    columns: {}\n    mos_range: {quality: [0, 5]}\n    max_missing_ratio: 0.1\n"
        "    splits: {strategy: random, seeds: [0], ratios: [0.6, 0.2, 0.2], group_by: prompt}\n"
    )
    monkeypatch.setenv("JEVIQA_DATA_ROOT", str(root))
    monkeypatch.setenv("JEVIQA_REGISTRY", str(reg))

    from jeviqa.data.dataset import IQADataset
    from jeviqa.data.prepare import prepare_dataset
    from jeviqa.data.registry import annotations_path, split_path
    from jeviqa.data.splits import make_and_save_splits
    from jeviqa.utils import read_jsonl

    meta = prepare_dataset("toy")
    assert meta["num_records"] == 40 and meta["matching"]["missing"] == 1
    recs = read_jsonl(annotations_path("toy"))
    assert recs[0]["quality"] == 1.0 and abs(recs[0]["quality_std"] - 0.3 * 4 / 5) < 1e-6
    assert 1.0 <= min(r["align"] for r in recs) and max(r["align"] for r in recs) <= 5.0
    make_and_save_splits("toy", recs, "random", [0], [0.6, 0.2, 0.2], "prompt")
    split = json.loads(split_path("toy", "random_seed0").read_text())
    by_id = {r["id"]: r["prompt"] for r in recs}
    tr = {by_id[i] for i in split["train"]}
    te = {by_id[i] for i in split["test"]}
    assert tr and te and not (tr & te)  # grouped by prompt -> no leakage
    ds = IQADataset([{"name": "toy", "split": "random_seed0"}], "train", ["quality", "align"])
    item = ds[0]
    assert item["image"].size == (8, 8) and set(item["labels"]) == {"quality", "align"}


def test_official_split_lists(tmp_path, monkeypatch):
    """AIGIQA-20K layout: labels in data.csv, official membership in info_{train,val,test}.csv."""
    root = tmp_path / "data"
    img_dir = root / "raw" / "t20k" / "images" / "x" / "train" / "train"
    ann_dir = root / "raw" / "t20k" / "annotations" / "y"
    img_dir.mkdir(parents=True)
    ann_dir.mkdir(parents=True)
    names = [f"M{i % 3}_{i:04d}.png" for i in range(30)]
    for n in names:
        Image.fromarray(np.zeros((4, 4, 3), np.uint8)).save(img_dir / n)
    pd.DataFrame({"name": names, "prompt": ["p"] * 30, "model": ["m"] * 30, "mos": np.linspace(0, 5, 30)}).to_csv(
        ann_dir / "data.csv", index=False)
    for split, sl in {"train": slice(0, 20), "val": slice(20, 24), "test": slice(24, 30)}.items():
        pd.DataFrame({"name": names[sl], "prompt": ["p"] * len(names[sl])}).to_csv(ann_dir / f"info_{split}.csv",
                                                                               index=False)
    for d in (img_dir.parents[1], ann_dir):
        (d / ".jeviqa_done").write_text("{}")
    reg = tmp_path / "reg.yaml"
    reg.write_text(
        "num_bins: 5\ndatasets:\n  t20k:\n    description: t\n    tasks: [quality]\n    sources: {}\n"
        "    columns: {image: name, prompt: prompt, quality: mos, generator: model}\n"
        "    annotation_patterns: ['**/data.csv']\n"
        "    split_lists: {train: '**/info_train.csv', val: '**/info_val.csv', test: '**/info_test.csv'}\n"
        "    mos_range: {}\n"
    )
    monkeypatch.setenv("JEVIQA_DATA_ROOT", str(root))
    monkeypatch.setenv("JEVIQA_REGISTRY", str(reg))
    from jeviqa.data.prepare import prepare_dataset
    from jeviqa.data.registry import annotations_path
    from jeviqa.data.splits import make_split
    from jeviqa.utils import read_jsonl

    prepare_dataset("t20k")
    recs = read_jsonl(annotations_path("t20k"))
    split = make_split(recs, "official", 0)
    assert [len(split[k]) for k in ("train", "val", "test")] == [20, 4, 6]
    assert all(r["quality"] is not None for r in recs)
