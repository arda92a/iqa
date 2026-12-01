"""Latency / throughput of the full scoring path (preprocess + forward), images already in memory."""
from __future__ import annotations

import time

import torch

from .evaluator import to_device


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def measure_latency(model, collator, dataset, device, batch_sizes=(1, 8), num_images: int = 64,
                    warmup: int = 3) -> dict:
    model.eval()
    items = dataset if isinstance(dataset, list) else [dataset[i] for i in range(min(num_images, len(dataset)))]
    items = items[:num_images]
    res = {}
    for bs in batch_sizes:
        batches = [items[i:i + bs] for i in range(0, len(items), bs)]
        for b in (batches * warmup)[:warmup]:
            model(to_device(collator(b)["inputs"], device))
        _sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t_pre = t_fwd = 0.0
        for b in batches:
            t0 = time.perf_counter()
            inputs = to_device(collator(b)["inputs"], device)
            _sync(device)
            t1 = time.perf_counter()
            model(inputs)
            _sync(device)
            t_pre += t1 - t0
            t_fwd += time.perf_counter() - t1
        n = len(items)
        res[f"bs{bs}"] = {
            "ms_per_image": 1000 * (t_pre + t_fwd) / n,
            "ms_per_image_forward": 1000 * t_fwd / n,
            "ms_per_image_preprocess": 1000 * t_pre / n,
            "images_per_s": n / (t_pre + t_fwd),
            "peak_mem_gb": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0,
            "num_images": n,
        }
    return res
