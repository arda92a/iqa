#!/usr/bin/env python
"""Adım 6: aynı backbone ve görsellerle gecikme / throughput karşılaştırması (sonuçlar W&B'ye de gider).

  qalign     : LM-head level-token (Deney 1), görev başına 1 forward
  regression : son gizli durum -> Linear -> skaler (Deney 2), tek forward
  jev        : karar başlıkları, tüm görevler için TEK forward
  generative : serbest açıklama + skor, generate() (System-2)

    python scripts/06_benchmark_speed.py --methods qalign generative --data aigiqa20k:official_seed0:test
    python scripts/06_benchmark_speed.py --ckpt outputs/exp01_qalign_baseline/<run>/best
"""
import time

from _bootstrap import cli


def add(ap):
    ap.add_argument("--ckpt", default=None, help="eğitilmiş checkpoint (zamanlama ağırlıktan bağımsız)")
    ap.add_argument("--methods", nargs="+", default=["qalign", "jev", "generative"])
    ap.add_argument("--data", default=None, help="name:split[:part]; yoksa sentetik 1024x1024 görseller")
    ap.add_argument("--num-images", type=int, default=64)
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--gen-tokens", type=int, default=256)
    ap.add_argument("--no-wandb", action="store_true")


def main():
    args, cfg = cli(__doc__, add)
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from PIL import Image

    from jeviqa.baselines.generative import generate_explanations
    from jeviqa.data.dataset import IQADataset
    from jeviqa.engine.builders import build_collator
    from jeviqa.engine.latency import measure_latency
    from jeviqa.engine.wandb_logger import WandbLogger
    from jeviqa.models import build_model, load_model
    from jeviqa.models.backbone import VLMBackbone
    from jeviqa.utils import get_logger, output_root, save_json

    log = get_logger("bench")
    assert torch.cuda.is_available(), "benchmark needs a GPU"
    device = torch.device("cuda")
    tasks = list(cfg.tasks)

    if args.data:
        name, split, part = (args.data.split(":") + ["test"])[:3]
        ds = IQADataset([{"name": name, "split": split}], part, tasks, max_samples=args.num_images)
        items = [ds[i] for i in range(len(ds))]
    else:
        rng = np.random.default_rng(0)
        items = [{"id": str(i), "dataset": "synthetic", "prompt": "an astronaut riding a horse on the moon",
                  "image": Image.fromarray(rng.integers(0, 255, (1024, 1024, 3), dtype=np.uint8)),
                  "labels": {t: (3.0, None) for t in tasks}} for i in range(args.num_images)]

    models = {}
    if args.ckpt:
        m = load_model(args.ckpt, merge_lora=True)
        models[m.method] = m
        backbone = m.backbone
    else:
        c = OmegaConf.merge(cfg, {"model": {"lora": {"enabled": False}, "gradient_checkpointing": False}})
        backbone = VLMBackbone(c.model)
    for meth in args.methods:
        if meth in ("jev", "qalign", "regression") and meth not in models:
            c = OmegaConf.merge(cfg, {"method": meth, "model": {"lora": {"enabled": False}}})
            models[meth] = build_model(c, backbone=backbone)
    rows = []
    for meth in args.methods:
        if meth == "generative":
            for bs in args.batch_sizes:
                batches = [items[i:i + bs] for i in range(0, len(items), bs)]
                generate_explanations(backbone, [it["image"] for it in batches[0]], [it["prompt"] for it in batches[0]],
                                      device, 8)
                torch.cuda.synchronize()
                t0, ntok = time.perf_counter(), 0
                for b in batches:
                    _, n = generate_explanations(backbone, [it["image"] for it in b], [it["prompt"] for it in b],
                                                 device, args.gen_tokens)
                    ntok += n
                torch.cuda.synchronize()
                sec = time.perf_counter() - t0
                rows.append({"method": meth, "batch_size": bs, "ms_per_image": 1000 * sec / len(items),
                             "images_per_s": len(items) / sec, "avg_gen_tokens": ntok / len(items)})
            continue
        model = models[meth].to(device).eval()
        col = build_collator(model.cfg, model.processor, train=False)
        lat = measure_latency(model, col, items, device, args.batch_sizes, len(items))
        for k, v in lat.items():
            rows.append({"method": meth, "batch_size": int(k[2:]), **v})
    base = {r["batch_size"]: r["ms_per_image"] for r in rows if r["method"] == "jev"}
    for r in rows:
        r["x_vs_jev"] = r["ms_per_image"] / base[r["batch_size"]] if r["batch_size"] in base else None
        log.info(r)
    print("\n| method | bs | ms/img | img/s | x vs jev |\n|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['method']} | {r['batch_size']} | {r['ms_per_image']:.1f} | {r['images_per_s']:.2f} | "
              f"{r['x_vs_jev'] or float('nan'):.2f} |")
    out = output_root() / "benchmarks" / f"speed_{time.strftime('%Y%m%d-%H%M%S')}.json"
    save_json({"args": vars(args), "gpu": torch.cuda.get_device_name(), "tasks": tasks, "rows": rows}, out)
    wb = WandbLogger(cfg, out.parent, not args.no_wandb, run_name=f"benchmark/{time.strftime('%Y%m%d-%H%M%S')}")
    if wb.active:
        import pandas as pd

        wb.run.log({"benchmark/latency": wb.wandb.Table(dataframe=pd.DataFrame(rows))})
        wb.finish()
    log.info(f"saved -> {out}")


if __name__ == "__main__":
    main()
