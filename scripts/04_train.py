#!/usr/bin/env python
"""Adım 4: eğitim + değerlendirme (aktif deney: configs/config.yaml -> experiment).

Tek GPU:
    python scripts/04_train.py
    python scripts/04_train.py experiment=exp00_smoke            # önce smoke test
    python scripts/04_train.py train.epochs=0                     # sadece zero-shot değerlendirme
Çoklu GPU:
    accelerate launch --num_processes 4 --mixed_precision bf16 scripts/04_train.py
5 random split (train.split_seeds=[0,1,2,3,4]) -> ardışık run'lar + <exp>/summary.md
"""
import copy

from _bootstrap import cli


def split_seed_overrides(cfg, seed: int):
    from jeviqa.config import apply_overrides

    c = copy.deepcopy(cfg)
    ovr = [f"run_tag=seed{seed}", f"seed={42 + seed}"]
    for i, e in enumerate(c.data.train):
        if "_seed" in e.split and e.split.startswith("random"):
            ovr.append(f"data.train.{i}.split={e.split.rsplit('_seed', 1)[0]}_seed{seed}")
    return apply_overrides(c, ovr)


def main():
    _, cfg = cli(__doc__)
    from jeviqa.engine.trainer import train
    from jeviqa.utils import output_root

    seeds = cfg.train.get("split_seeds")
    if not seeds:
        train(cfg)
        return
    for s in seeds:
        train(split_seed_overrides(cfg, int(s)))
    import subprocess
    import sys
    from pathlib import Path

    subprocess.run([sys.executable, str(Path(__file__).parent / "aggregate_results.py"),
                    str(output_root() / cfg.exp_name)], check=False)


if __name__ == "__main__":
    main()
