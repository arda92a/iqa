#!/usr/bin/env python
"""Adım 2: birleşik annotations.jsonl + train/val/test split dosyaları.

Önce her veri setinin tablolarını ve otomatik kolon eşlemesini yazdırır (--no-inspect ile kapat).
    python scripts/02_prepare_data.py
    python scripts/02_prepare_data.py --datasets aigiqa20k --splits-only
"""
import subprocess
import sys
from pathlib import Path

from _bootstrap import cli


def add(ap):
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--splits-only", action="store_true")
    ap.add_argument("--no-inspect", action="store_true")
    ap.add_argument("--max-missing-ratio", type=float, default=None)


def main():
    args, cfg = cli(__doc__, add)
    from jeviqa.config import datasets_in_config
    from jeviqa.data.prepare import prepare_dataset
    from jeviqa.data.registry import annotations_path, get_spec, list_datasets, processed_dir
    from jeviqa.data.splits import make_and_save_splits
    from jeviqa.utils import get_logger, load_json, read_jsonl

    log = get_logger("prepare")
    names = list_datasets() if args.all else (args.datasets or datasets_in_config(cfg))
    failed = []
    for n in names:
        try:
            if not args.splits_only:
                if not args.no_inspect:
                    subprocess.run([sys.executable, str(Path(__file__).parent / "inspect_dataset.py"), n], check=False)
                prepare_dataset(n, args.max_missing_ratio)
            s = get_spec(n).splits
            make_and_save_splits(n, read_jsonl(annotations_path(n)), s.strategy, list(s.seeds), list(s.ratios),
                                 s.get("group_by"))
            meta = load_json(processed_dir(n) / "meta.json")
            log.info(f"[{n}] records={meta['num_records']} ranges={meta['mos_ranges']} matching={meta['matching']}")
        except Exception as e:  # noqa: BLE001
            log.error(f"[{n}] FAILED: {e}")
            failed.append(n)
    if failed:
        log.error(f"failed: {failed} -> python scripts/inspect_dataset.py <name>, configs/data/datasets.yaml'ı düzelt")
        sys.exit(1)
    log.info("CHECK the column mapping above, then: python scripts/03_download_models.py")


if __name__ == "__main__":
    main()
