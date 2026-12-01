#!/usr/bin/env python
"""Inspect downloaded files: image counts, every annotation table with its columns and auto-mapping.

Use this to verify/override `columns:` in configs/data/datasets.yaml before `prepare_data.py`.

    python scripts/inspect_dataset.py aigciqa2023
"""
from _bootstrap import cli


def add(ap):
    ap.add_argument("name")
    ap.add_argument("--rows", type=int, default=3)


def main():
    args, _ = cli(__doc__, add)
    from jeviqa.data.files import completed_dirs, count_images, iter_tables
    from jeviqa.data.prepare import _container, read_table, resolve_columns
    from jeviqa.data.registry import get_spec, raw_dir

    spec = get_spec(args.name)
    overrides = _container(spec.get("columns"))
    roots = completed_dirs(raw_dir(args.name)) or [raw_dir(args.name)]
    for r in roots:
        print(f"\n=== {r}  (images: {count_images(r)})")
        for t in iter_tables(r):
            df = read_table(t)
            if df is None:
                print(f"  - {t.relative_to(r)}: <unreadable>")
                continue
            print(f"  - {t.relative_to(r)}: {df.shape[0]} rows x {df.shape[1]} cols")
            print(f"    columns: {list(df.columns)[:30]}")
            print(f"    auto-mapping: {resolve_columns(df, overrides, list(spec.tasks))}")
            print("    " + df.head(args.rows).to_string(max_colwidth=40).replace("\n", "\n    "))


if __name__ == "__main__":
    main()
