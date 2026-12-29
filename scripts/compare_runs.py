#!/usr/bin/env python
"""İki koşunun test tahminlerini AYNI görseller üzerinde karşılaştırır (eşleştirilmiş bootstrap, GPU gerekmez).

    python scripts/compare_runs.py outputs/exp04_lowres/<run> outputs/exp02_linear_mse/<run>

Fark = B - A. A = düşük çözünürlüklü koşu olmalı. Sonuç ayrıca A'nın max_pixels sınırında küçültülen / küçültülmeyen görseller için verilir.
Güven aralığı test görsellerinin örnekleme belirsizliğidir; eğitim seed'i farkını İÇERMEZ.
"""
from pathlib import Path

import numpy as np
from _bootstrap import cli


def add(ap):
    ap.add_argument("run_a", help="referans koşu klasörü")
    ap.add_argument("run_b", help="yeni koşu klasörü")
    ap.add_argument("--task", default="quality")
    ap.add_argument("--group", default="test")
    ap.add_argument("--reps", type=int, default=1000)


def main():
    args, _ = cli(__doc__, add)
    import pandas as pd
    from omegaconf import OmegaConf
    from PIL import Image

    from jeviqa.metrics import paired_bootstrap
    from jeviqa.utils.io import data_root, read_jsonl

    t = args.task
    a, b = (pd.read_csv(Path(r) / "best" / f"pred_{args.group}.csv") for r in (args.run_a, args.run_b))
    cols = ["id", f"{t}_pred", f"{t}_gt"]
    df = a[cols + ["dataset"]].merge(b[cols], on="id", suffixes=("_a", "_b"), validate="one_to_one")
    if len(df) != len(a) or len(df) != len(b):
        raise SystemExit(f"koşular aynı test setinde değil: {len(a)} / {len(b)} görsel, ortak {len(df)}")
    if not np.allclose(df[f"{t}_gt_a"], df[f"{t}_gt_b"], equal_nan=True):
        raise SystemExit("iki koşunun MOS değerleri farklı")
    df = df.dropna(subset=[f"{t}_gt_a"])

    paths = {r["id"]: r["image"] for d in df.dataset.unique()
             for r in read_jsonl(data_root() / "processed" / d / "annotations.jsonl")}

    def pixels(i):
        with Image.open(data_root() / paths[i]) as im:  # header only
            return im.width * im.height

    cap = int(OmegaConf.load(Path(args.run_a) / "best" / "config.yaml").model.max_pixels)
    big = df.id.map(pixels).to_numpy() > cap
    print(f"A = {args.run_a}\nB = {args.run_b}\nA'nın piksel sınırı: {cap}\n")
    print("| görseller | n | metrik | A | B | fark (B-A) | %95 GA |\n|---|---|---|---|---|---|---|")
    for name, sel in (("hepsi", np.ones(len(df), bool)), ("A'da küçültülen", big), ("A'da küçültülmeyen", ~big)):
        s = df[sel]
        if len(s) < 10:
            print(f"| {name} | {len(s)} | - | - | - | - | - |")
            continue
        res = paired_bootstrap(s[f"{t}_pred_a"], s[f"{t}_pred_b"], s[f"{t}_gt_a"], reps=args.reps)
        for k, r in res.items():
            print(f"| {name} | {len(s)} | {k.upper()} | {r['a']:.4f} | {r['b']:.4f} | {r['diff']:+.4f} "
                  f"| [{r['lo']:+.4f}, {r['hi']:+.4f}] |")


if __name__ == "__main__":
    main()
