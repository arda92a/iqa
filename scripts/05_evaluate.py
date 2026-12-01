#!/usr/bin/env python
"""Adım 5: bir checkpoint'i istenen veri/split'lerde değerlendir (opsiyonel yeniden kalibrasyon, W&B).

    python scripts/05_evaluate.py --ckpt outputs/exp01_qalign_baseline/<run>/best \
        --eval aigiqa20k:official_seed0:test agiqa3k:all --calibrate-on aigiqa20k:official_seed0:val
"""
from pathlib import Path

from _bootstrap import cli


def add(ap):
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--eval", nargs="+", required=True, help="name:split[:part]")
    ap.add_argument("--calibrate-on", default=None, help="name:split[:part]")
    ap.add_argument("--out", default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--no-wandb", action="store_true")


def parse(spec: str):
    name, split, part = (spec.split(":") + ["test"])[:3]
    return [{"name": name, "split": split}], part


def main():
    args, central = cli(__doc__, add)
    import torch

    from jeviqa.engine import evaluator as ev
    from jeviqa.engine.builders import build_loader
    from jeviqa.engine.wandb_logger import WandbLogger
    from jeviqa.models import CALIB_FILE, load_model
    from jeviqa.utils import get_logger, save_json

    log = get_logger("evaluate")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.ckpt, merge_lora=True).to(device)
    cfg = model.cfg
    cfg.wandb = central.wandb
    if args.batch_size:
        cfg.train.eval_batch_size = args.batch_size
    out = Path(args.out or Path(args.ckpt) / "eval")
    wb = WandbLogger(cfg, out, not args.no_wandb, run_name=f"eval/{cfg.exp_name}/{Path(args.ckpt).parent.name}")
    temps = model.temperatures()
    if args.calibrate_on:
        ents, part = parse(args.calibrate_on)
        res = ev.run_inference(model, build_loader(cfg, model.processor, ents, part, False), device, "calib")
        temps = ev.calibrate(res)
        save_json({"temperatures": temps, "fitted_on": args.calibrate_on}, out / CALIB_FILE)
        log.info(f"temperatures: {temps}")
    results = {}
    for spec in args.eval:
        ents, part = parse(spec)
        res = ev.run_inference(model, build_loader(cfg, model.processor, ents, part, False), device, spec)
        m = ev.compute_metrics(res, temps)
        tag = spec.replace(":", "_")
        df = ev.save_predictions(res, out / f"pred_{tag}.csv", temps)
        results[spec] = m
        log.info(f"[{spec}] {ev.format_metrics(m)}")
        wb.log_metrics(f"eval/{tag}", m, summary=True)
        wb.log_predictions(df, tag, model.tasks)
    save_json(results, out / "metrics.json")
    wb.finish()
    log.info(f"saved -> {out}")


if __name__ == "__main__":
    main()
