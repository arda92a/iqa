#!/usr/bin/env python
"""Eğitilmiş bir checkpoint ile rastgele görselleri skorla. Girdi CSV: `image` (yol) ve `prompt` kolonları.

    python scripts/predict.py --ckpt outputs/.../best --input my_images.csv --output scores.csv
"""
from _bootstrap import cli


def add(ap):
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch-size", type=int, default=8)


def main():
    args, _ = cli(__doc__, add)
    import pandas as pd
    import torch
    from PIL import Image
    from tqdm import tqdm

    from jeviqa.engine.builders import build_collator
    from jeviqa.engine.evaluator import to_device
    from jeviqa.models import load_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.ckpt, merge_lora=True).to(device)
    col = build_collator(model.cfg, model.processor, train=False)
    df = pd.read_csv(args.input)
    prompts = df["prompt"].fillna("").tolist() if "prompt" in df else [""] * len(df)
    outs = {f"{t}_{k}": [] for t in model.tasks for k in ("score", "std", "entropy")}
    for i in tqdm(range(0, len(df), args.batch_size)):
        items = [{"id": str(j), "dataset": "user", "image": Image.open(df["image"][j]).convert("RGB"),
                  "prompt": prompts[j], "labels": {}} for j in range(i, min(i + args.batch_size, len(df)))]
        pred = model.predict(to_device(col(items)["inputs"], device), calibrated=True)
        for t, d in pred.items():
            for k in ("score", "std", "entropy"):
                v = d.get(k)
                outs[f"{t}_{k}"] += v.cpu().tolist() if v is not None else [float("nan")] * len(items)
    for k, v in outs.items():
        df[k] = v
    df.to_csv(args.output, index=False)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
