"""Shared CLI bootstrap: makes `import jeviqa` work, loads the central config, exports paths.

Every script accepts:
    --config PATH          central config (default: configs/config.yaml)
    key=value ...          overrides, e.g.  experiment=exp00_smoke  train.lr=5e-5  wandb.mode=offline
"""
import argparse
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def cli(doc: str, add_args=None):
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="central config yaml (default: configs/config.yaml)")
    if add_args:
        add_args(ap)
    ap.add_argument("overrides", nargs="*", help="key=value overrides (experiment=..., train.lr=...)")
    args = ap.parse_intermixed_args()
    from jeviqa.config import load_config, setup_environment

    cfg = load_config(args.overrides, central=args.config)
    setup_environment(cfg)  # before transformers / huggingface_hub are imported
    return args, cfg
