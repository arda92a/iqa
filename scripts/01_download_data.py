#!/usr/bin/env python
"""Adım 1: veri setlerini indir -> <paths.data_root>/raw/

Varsayılan: aktif deneyin (config.yaml -> experiment) kullandığı veri setleri.
    python scripts/01_download_data.py
    python scripts/01_download_data.py --datasets agiqa3k aigciqa2023
    python scripts/01_download_data.py --all
    python scripts/01_download_data.py --list
"""
import sys

from _bootstrap import cli


def add(ap):
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--all", action="store_true", help="registry'deki bütün veri setleri")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--remove-archives", action="store_true", help="çıkardıktan sonra zip'leri sil")
    ap.add_argument("--list", action="store_true")


def main():
    args, cfg = cli(__doc__, add)
    from jeviqa.config import datasets_in_config
    from jeviqa.data.download import download_dataset
    from jeviqa.data.registry import get_spec, list_datasets
    from jeviqa.utils import data_root, get_logger

    log = get_logger("download")
    if args.list:
        for n in list_datasets():
            print(f"{n:14s} {get_spec(n).description}")
        return
    names = list_datasets() if args.all else (args.datasets or datasets_in_config(cfg))
    log.info(f"experiment={cfg.experiment} datasets={names} data_root={data_root()}")
    failed = []
    for n in names:
        try:
            download_dataset(n, force=args.force, remove_archives=args.remove_archives)
        except Exception as e:  # noqa: BLE001
            log.error(f"[{n}] FAILED: {e}")
            failed.append(n)
    if failed:
        log.error(f"failed: {failed}")
        sys.exit(1)
    log.info("all downloads done -> next: python scripts/02_prepare_data.py")


if __name__ == "__main__":
    main()
