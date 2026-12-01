#!/usr/bin/env python
"""Adım 3: VLM ağırlıklarını HF cache'e indir (varsayılan: aktif deneyin modeli).

    python scripts/03_download_models.py
    python scripts/03_download_models.py --models Qwen/Qwen2.5-VL-7B-Instruct Qwen/Qwen2.5-VL-3B-Instruct
"""
import os

from _bootstrap import cli


def add(ap):
    ap.add_argument("--models", nargs="+", default=None)


def main():
    args, cfg = cli(__doc__, add)
    from huggingface_hub import snapshot_download

    for m in args.models or [cfg.model.name_or_path]:
        print(f"==> {m}")
        path = snapshot_download(m, token=os.environ.get("HF_TOKEN"),
                                 allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.py", "*.jinja"])
        print(f"    cached at {path}")


if __name__ == "__main__":
    main()
