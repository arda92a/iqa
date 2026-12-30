#!/usr/bin/env python
"""Deney 5b ön adımı: her görsel için prompt kelimelerinin görseldeki kanıtını hesapla ve diske yaz (bir kez).

    python scripts/prompt_evidence.py experiment=exp05b_evidence            # tüm train/val/test
    python scripts/prompt_evidence.py experiment=exp05b_evidence --check    # sadece 60 val görselinde kontrol

Kanıt = log p(kelime | görsel, önceki kelimeler) - log p(kelime | önceki kelimeler), dondurulmuş orijinal modelden.
Yarıda kesilirse aynı komut kaldığı yerden devam eder. Önce kontrol çalışır: aynı prompt'a doğru görsel, başka bir
görselden yüksek kanıt vermiyorsa script durur. (Metin sabit: farklı prompt'ların kanıt ortalamaları kıyaslanamaz.)
"""
import json
import time

from _bootstrap import cli

CHECK_N = 60


def add(ap):
    ap.add_argument("--check", action="store_true", help="sadece kontrol, dosya yazma")


def main():
    args, cfg = cli(__doc__, add)
    import numpy as np
    import torch
    from scipy.stats import spearmanr
    from torch.utils.data import DataLoader, Subset

    from jeviqa.data.dataset import IQADataset
    from jeviqa.data.evidence import CaptionCollator, evidence_path, read_evidence, token_logprobs
    from jeviqa.engine.builders import entries
    from jeviqa.engine.evaluator import to_device
    from jeviqa.models.backbone import VLMBackbone
    from jeviqa.utils import get_logger

    log = get_logger("evidence")
    if cfg.method != "evidence":
        raise SystemExit("bu script method: evidence olan bir deney ister (experiment=exp05b_evidence)")
    cfg.model.lora.enabled = False  # frozen pretrained weights
    cfg.model.gradient_checkpointing = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bb = VLMBackbone(cfg.model).to(device).eval()
    coll = CaptionCollator(bb.processor, int(cfg.evidence.max_prompt_tokens))

    val = IQADataset(entries(cfg, "val"), "val", cfg.tasks, max_samples=CHECK_N, seed=0)
    items = [val[i] for i in range(len(val))]
    wins = []
    for i, it in enumerate(items):
        def mean_logprob(image):  # same prompt, so the text-only term cancels in the comparison
            x, ids = coll.encode(it["prompt"], image)
            return np.mean(token_logprobs(bb, to_device(x, device), ids))

        other = items[(i + 1) % len(items)]
        if it["prompt"].strip() and it["prompt"] != other["prompt"]:
            wins.append(mean_logprob(it["image"]) > mean_logprob(other["image"]))
    rate = float(np.mean(wins))
    log.info(f"check: the true image supports its prompt better than another image in {100 * rate:.0f}% of {len(wins)} images")
    if cfg.evidence.require_check and rate < 0.8:
        raise SystemExit("kontrol başarısız: kanıt sinyali doğru görseli ayırt etmiyor, eğitime geçme")
    if args.check:
        return

    text_cache, rows, t0, n = {}, [], time.time(), 0
    for part in ("val", "test", "train"):
        for ent in entries(cfg, part):
            path = evidence_path(cfg, ent["name"])
            path.parent.mkdir(parents=True, exist_ok=True)
            done = read_evidence(path)
            if path.exists() and not path.read_bytes().endswith(b"\n"):  # torn last line of a killed run
                with open(path, "a") as f:
                    f.write("\n")
            ds = IQADataset([ent], part, cfg.tasks)
            todo = [i for i, r in enumerate(ds.records) if r["id"] not in done]
            log.info(f"{ent['name']}:{part}: {len(todo)} of {len(ds)} images left -> {path}")
            loader = DataLoader(Subset(ds, todo), batch_size=1, collate_fn=coll, num_workers=int(cfg.data.num_workers))
            rows = []
            with open(path, "a", encoding="utf-8") as f:
                for b in loader:
                    key = b["prompt"]
                    if key not in text_cache:
                        text_cache[key] = token_logprobs(bb, to_device(b["text_inputs"], device), b["ids"])
                    img = token_logprobs(bb, to_device(b["inputs"], device), b["ids"])
                    txt = text_cache[key]
                    f.write(json.dumps({"id": b["id"], "ids": b["ids"], "img": [round(v, 4) for v in img],
                                        "txt": [round(v, 4) for v in txt]}) + "\n")
                    if img:
                        rows.append((float(np.mean(np.subtract(img, txt))), b["mos"]))
                    n += 1
                    if n % 100 == 0:
                        f.flush()
                        log.info(f"{part} {len(rows)}/{len(todo)} ({1000 * (time.time() - t0) / n:.0f} ms/image)")
            if len(rows) > 10:
                log.info(f"{ent['name']}:{part}: SRCC(mean evidence, MOS) = {spearmanr(*zip(*rows))[0]:.4f}")


if __name__ == "__main__":
    main()
