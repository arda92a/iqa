"""Generic accelerate training loop for every method (jev | qalign) with W&B logging.

Flow:  [epoch 0 eval = zero-shot]  ->  epochs (step logs, epoch logs, val eval, best ckpt)
       ->  best ckpt  ->  temperature calibration on val  ->  test + cross evals  ->  latency
"""
from __future__ import annotations

import gc
import json
import math
import time
from datetime import timedelta
from pathlib import Path

import torch
from accelerate import Accelerator, InitProcessGroupKwargs
from omegaconf import DictConfig, OmegaConf
from transformers import get_cosine_schedule_with_warmup

from ..models import CALIB_FILE, TRAINABLE_FILE, IQAModel, build_model
from ..utils.io import output_root, save_json
from ..utils.logging import add_file_handler, get_logger
from ..utils.seed import seed_everything
from . import evaluator as ev
from .builders import build_collator, build_criterion, build_dataset, build_loader, entries
from .latency import measure_latency
from .wandb_logger import WandbLogger

log = get_logger(__name__)


def run_dir_for(cfg: DictConfig) -> Path:
    if not cfg.get("run_tag"):
        cfg.run_tag = time.strftime("%Y%m%d-%H%M%S")
    return output_root() / str(cfg.exp_name) / str(cfg.run_tag)


def _param_groups(model: IQAModel, cfg: DictConfig):
    head, back = [], []
    for n, p in model.named_parameters():
        if p.requires_grad:
            (head if (n.startswith("heads.") or n == "layer_logits") else back).append(p)
    groups = []
    if head:
        groups.append({"params": head, "lr": float(cfg.train.head_lr), "weight_decay": float(cfg.train.weight_decay)})
    if back:
        groups.append({"params": back, "lr": float(cfg.train.lr), "weight_decay": 0.0})
    return groups


def evaluate_split(model, cfg, ents, part, device, desc, temps=None):
    loader = build_loader(cfg, model.processor, ents, part, train=False)
    t0 = time.perf_counter()
    res = ev.run_inference(model, loader, device, desc=desc)
    res["eval_seconds"] = time.perf_counter() - t0
    return res, ev.compute_metrics(res, temps)


def train(cfg: DictConfig) -> Path:
    mp = cfg.train.mixed_precision
    mp = "no" if mp in (None, False, "no", "none") else str(mp)  # YAML parses `no` as False
    accelerator = Accelerator(
        mixed_precision=mp,
        gradient_accumulation_steps=int(cfg.train.grad_accum),
        kwargs_handlers=[InitProcessGroupKwargs(timeout=timedelta(hours=3))],
    )
    seed_everything(int(cfg.seed))
    run_dir = run_dir_for(cfg)
    is_main = accelerator.is_main_process
    if is_main:
        run_dir.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(cfg, run_dir / "config.yaml", resolve=True)
        add_file_handler(run_dir / "train.log")
        log.info(f"run dir: {run_dir}\n{OmegaConf.to_yaml(cfg, resolve=True)}")
    wb = WandbLogger(cfg, run_dir, is_main, run_name=f"{cfg.exp_name}/{cfg.run_tag}")

    model = build_model(cfg)
    criterion = build_criterion(cfg).to(accelerator.device)
    val_ents = entries(cfg, "val")
    epochs = int(cfg.train.epochs)
    trainable_n = model.num_trainable()
    if trainable_n == 0 and epochs > 0:
        log.warning("no trainable parameters -> evaluation only")
        epochs = 0
    wb.log_summary({"params/trainable_M": trainable_n / 1e6})

    train_loader, opt, sched, steps_per_epoch, total = None, None, None, 1, 0
    if epochs > 0:
        train_loader = build_loader(cfg, model.processor, entries(cfg, "train"), "train", train=True)
        opt = torch.optim.AdamW(_param_groups(model, cfg), betas=(0.9, 0.999))
        model, opt, train_loader = accelerator.prepare(model, opt, train_loader)
        steps_per_epoch = math.ceil(len(train_loader) / int(cfg.train.grad_accum))
        total = steps_per_epoch * epochs
        sched = get_cosine_schedule_with_warmup(opt, int(total * float(cfg.train.warmup_ratio)), total)
        log.info(f"train samples={len(train_loader.dataset)} steps/epoch={steps_per_epoch} total={total} "
                 f"world={accelerator.num_processes}")
    else:
        model = model.to(accelerator.device)

    best, step = -float("inf"), 0
    history = []
    eval_every = cfg.train.get("eval_every_steps")

    def do_eval(epoch_value: float, tag: str):
        nonlocal best
        accelerator.wait_for_everyone()
        if is_main:
            core = accelerator.unwrap_model(model)
            res, m = evaluate_split(core, cfg, val_ents, "val", accelerator.device, f"val@{tag}")
            history.append({"epoch": epoch_value, "step": step, "tag": tag, "score": m["score"], "overall": m["overall"]})
            log.info(f"[val {tag}] {ev.format_metrics(m)}")
            improved = m["score"] > best
            if improved:
                best = m["score"]
                core.save(run_dir / "best")
                save_json({"step": step, "epoch": epoch_value, "tag": tag, **m}, run_dir / "best" / "val_metrics.json")
                log.info(f"  new best ({best:.4f}) -> {run_dir / 'best'}")
            wb.log_metrics("val", m, {"epoch": epoch_value, "val/best_score": best,
                                      "val/eval_seconds": res["eval_seconds"]})
            core.train()
        accelerator.wait_for_everyone()

    if cfg.train.get("eval_before_training", True) or epochs == 0:
        do_eval(0.0, "epoch0_zeroshot")
    elif cfg.train.get("zeroshot_metrics") and is_main:
        # reuse a previously computed zero-shot val result (e.g. <old_run>/best/val_metrics.json) as epoch 0
        from ..utils.io import load_json

        m = load_json(cfg.train.zeroshot_metrics)
        history.append({"epoch": 0.0, "step": 0, "tag": "epoch0_zeroshot(imported)", "score": m["score"],
                        "overall": m["overall"]})
        wb.log_metrics("val", m, {"epoch": 0.0})
        wb.log_summary({"zeroshot/imported_from": 1.0})
        log.info(f"[val epoch0_zeroshot imported from {cfg.train.zeroshot_metrics}] {ev.format_metrics(m)}")

    t_start = time.time()
    gnorm = None
    for epoch in range(epochs):
        model.train()
        ep_loss, ep_n, t_ep = 0.0, 0, time.time()
        for batch in train_loader:
            with accelerator.accumulate(model):
                out = model(batch["inputs"], **batch.get("model_kwargs", {}))
                loss, logs = criterion(out, batch["targets"])
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    gnorm = accelerator.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], float(cfg.train.max_grad_norm))
                opt.step()
                opt.zero_grad(set_to_none=True)
            ep_loss += logs["loss"]
            ep_n += 1
            if not accelerator.sync_gradients:
                continue
            sched.step()
            step += 1
            frac_epoch = step / steps_per_epoch
            if is_main and step % int(cfg.wandb.log_every_steps) == 0:
                lrs = sched.get_last_lr()
                wb.log({"trainer/global_step": step, "train/epoch": frac_epoch, "train/lr": lrs[-1],
                        "train/grad_norm": float(gnorm) if gnorm is not None else float("nan"),
                        **{f"train/{k}": v for k, v in logs.items()}})
            if is_main and step % int(cfg.train.log_every) == 0:
                log.info(f"ep {epoch + 1}/{epochs} step {step}/{total} loss {logs['loss']:.4f} "
                         f"lr {sched.get_last_lr()[-1]:.2e} ({(time.time() - t_start) / step:.2f}s/step)")
            if eval_every and step % int(eval_every) == 0 and step % steps_per_epoch != 0:
                do_eval(frac_epoch, f"step{step}")
        # ---- epoch end
        ep_stats = torch.tensor([ep_loss, ep_n], device=accelerator.device)
        ep_stats = accelerator.reduce(ep_stats, reduction="sum")
        if is_main:
            wb.log({"epoch": float(epoch + 1), "epoch/train_loss": float(ep_stats[0] / ep_stats[1]),
                    "epoch/minutes": (time.time() - t_ep) / 60})
        do_eval(float(epoch + 1), f"epoch{epoch + 1}")
        if is_main and cfg.train.save_last:
            accelerator.unwrap_model(model).save(run_dir / "last")

    accelerator.wait_for_everyone()
    if is_main:
        save_json(history, run_dir / "val_history.json")
        core = accelerator.unwrap_model(model)
        if not (run_dir / "best" / TRAINABLE_FILE).exists():
            core.save(run_dir / "best")
        final_eval(core, cfg, run_dir / "best", accelerator.device, wb)
        wb.log_summary({"best/val_score": best,
                        "best/epoch": max(history, key=lambda h: h["score"])["epoch"] if history else 0})
    wb.finish()
    accelerator.wait_for_everyone()
    accelerator.free_memory()  # release references before a possible next run (split_seeds)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return run_dir


def final_eval(model: IQAModel, cfg: DictConfig, ckpt_dir: Path, device, wb: WandbLogger | None = None) -> dict:
    """Best weights -> temperature calibration on val -> test + cross evals -> latency."""
    wb = wb or WandbLogger(cfg, ckpt_dir, False, "")
    model.load_trainable(ckpt_dir / TRAINABLE_FILE)
    model.eval()
    temps = {}
    if cfg.calibration.enabled:
        val_res, _ = evaluate_split(model, cfg, entries(cfg, "val"), "val", device, "calib/val")
        temps = ev.calibrate(val_res)
        model.set_temperatures(temps)
        model.save(ckpt_dir)
        save_json({"temperatures": temps, "fitted_on": "val"}, ckpt_dir / CALIB_FILE)
        log.info(f"temperatures: {temps}")
        wb.log_summary({f"calibration/T_{t}": v for t, v in temps.items()})
    results = {}
    groups = [("test", entries(cfg, "test"), "test")]
    for e in (OmegaConf.to_container(cfg.data.cross_eval, resolve=True) if cfg.data.get("cross_eval") else []):
        groups.append((f"cross_{e['name']}_{e['split']}", [e], "test"))
    for name, ents, part in groups:
        res, m = evaluate_split(model, cfg, ents, part, device, name, temps)
        df = ev.save_predictions(res, ckpt_dir / f"pred_{name}.csv", temps)
        results[name] = m
        log.info(f"[{name}] {ev.format_metrics(m)}")
        prefix = "test" if name == "test" else f"cross/{name[6:]}"
        n = len(res["ids"])
        wb.log_metrics(prefix, m, {f"{prefix}/eval_ms_per_image": 1000 * res["eval_seconds"] / max(n, 1)},
                       summary=True)
        wb.log_predictions(df, name, model.tasks)
    if cfg.latency.enabled:
        ds = build_dataset(cfg, entries(cfg, "test"), "test", train=False)
        lat = measure_latency(model, build_collator(cfg, model.processor, train=False), ds, device,
                              list(cfg.latency.batch_sizes), int(cfg.latency.num_images), int(cfg.latency.warmup))
        results["latency"] = lat
        log.info(f"latency: {json.dumps(lat, indent=1)}")
        wb.log_summary({"latency": lat})
        if torch.cuda.is_available() and wb.active:
            wb.run.summary["latency/gpu"] = torch.cuda.get_device_name(device)
    save_json(results, ckpt_dir / "test_metrics.json")
    log.info(json.dumps({k: v.get("score") for k, v in results.items() if isinstance(v, dict)}, indent=2))
    return results
