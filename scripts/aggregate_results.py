#!/usr/bin/env python
"""Aggregate test metrics over runs (e.g. 5 random splits) -> mean ± std table.

    python scripts/aggregate_results.py outputs/<exp_name>
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jeviqa.utils import load_json, save_json  # noqa: E402

KEYS = ("srcc", "plcc", "krcc", "rmse")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_dir")
    args = ap.parse_args()
    exp = Path(args.exp_dir)
    files = sorted(exp.glob("*/best/test_metrics.json"))
    if not files:
        print(f"no runs with best/test_metrics.json under {exp}")
        return
    acc = defaultdict(list)  # (group, task, key) -> values
    calib = defaultdict(list)
    for f in files:
        for group, m in load_json(f).items():
            if "overall" not in m:  # e.g. latency
                continue
            for task, tm in m["overall"].items():
                for k in KEYS:
                    if k in tm:
                        acc[(group, task, k)].append(tm[k])
                for k in ("ece", "nll_cls", "coverage@90"):
                    if k in tm.get("calib_T", {}):
                        calib[(group, task, k)].append(tm["calib_T"][k])
    summary = {f"{g}/{t}/{k}": {"mean": float(np.mean(v)), "std": float(np.std(v)), "n": len(v)}
               for (g, t, k), v in {**acc, **calib}.items()}
    save_json({"runs": [str(f) for f in files], "summary": summary}, exp / "summary.json")

    groups = sorted({g for g, _, _ in acc})
    lines = [f"# {exp.name}  ({len(files)} runs)", ""]
    for g in groups:
        lines += [f"## {g}", "", "| task | SRCC | PLCC | KRCC | RMSE | ECE (T) | Cov@90 (T) |", "|---|---|---|---|---|---|---|"]
        for t in sorted({t for gg, t, _ in acc if gg == g}):
            def fmt(d, k):
                v = d.get((g, t, k))
                return f"{np.mean(v):.4f} ± {np.std(v):.4f}" if v else "-"
            lines.append(f"| {t} | {fmt(acc, 'srcc')} | {fmt(acc, 'plcc')} | {fmt(acc, 'krcc')} | {fmt(acc, 'rmse')} "
                         f"| {fmt(calib, 'ece')} | {fmt(calib, 'coverage@90')} |")
        lines.append("")
    (exp / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
