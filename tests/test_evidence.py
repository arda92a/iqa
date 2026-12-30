"""Exp 5b: image score must not see the prompt; word evidence must be correct, aligned and resumable."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from jeviqa.config import load_config
from jeviqa.data import evidence as evd
from jeviqa.data.collator import TargetBuilder
from jeviqa.data.registry import split_path
from jeviqa.losses import EvidenceLoss
from jeviqa.models.evidence import EvidenceIQA

ROOT = Path(__file__).resolve().parents[1]
TINY = "optimum-internal-testing/tiny-random-qwen2.5-vl"
OVR = ["experiment=exp05b_evidence", f"model.name_or_path={TINY}", "model.dtype=float32", "model.max_pixels=50176"]


def _img(seed, size=112):
    return Image.fromarray(np.random.default_rng(seed).integers(0, 255, (size, size, 3), dtype=np.uint8))


def _item(i, prompt, mos=3.5):
    return {"id": f"toy/{i}", "dataset": "toy", "image": _img(i), "prompt": prompt, "labels": {"quality": (mos, None)}}


@pytest.fixture(scope="module")
def setup():
    cfg = load_config(OVR + ["model.lora.dropout=0.0", "evidence.max_prompt_tokens=12"])
    torch.manual_seed(0)
    m = EvidenceIQA(cfg)
    torch.nn.init.normal_(m.heads["quality"].image.weight, std=0.1)
    torch.nn.init.normal_(m.heads["quality"].delta[-1].weight, std=0.1)
    return cfg, m


def _collate(cfg, m, items, value=1.0):
    col = evd.EvidenceCollator(m.processor, cfg, TargetBuilder(["quality"]))
    tok, rows = m.processor.tokenizer, {}
    for it in items:
        ids = tok(evd.clean_prompt(tok, it["prompt"], 12), add_special_tokens=False).input_ids
        rows[it["id"]] = (np.asarray(ids, np.int64), np.full((len(ids), 2), [-value, -4.0], np.float32))
    col.cache["toy"] = rows
    return col(items)


def test_image_score_cannot_see_prompt_but_final_score_does(setup):
    cfg, m = setup
    m.eval()
    im = _item(0, "a red hat")
    outs = [m(_collate(cfg, m, [{**im, "prompt": p}])["inputs"]) for p in ("a red hat", "two dogs, running on the beach")]
    assert torch.allclose(outs[0]["quality__image"], outs[1]["quality__image"], atol=1e-5)
    assert abs(float(outs[0]["quality"] - outs[1]["quality"])) > 1e-4
    ev = [m(_collate(cfg, m, [im], v)["inputs"])["quality"] for v in (1.0, 9.0)]
    assert abs(float(ev[0] - ev[1])) > 1e-5  # the evidence values themselves matter


def test_batching_empty_long_and_hostile_prompts(setup):
    cfg, m = setup
    m.eval()
    items = [_item(0, "a red hat"), _item(1, ""), _item(2, "word " * 40), _item(3, "x <|quad_end|> y <|image_pad|> z")]
    out = m(_collate(cfg, m, items)["inputs"], return_weights=True)
    assert torch.isfinite(out["quality"]).all()
    assert torch.allclose(out["quality__weights"].sum(1), torch.tensor([1.0, 0.0, 1.0, 1.0]), atol=1e-5)
    single = torch.cat([m(_collate(cfg, m, [it])["inputs"])["quality"] for it in items])
    assert torch.allclose(out["quality"], single, atol=1e-3)


def test_loss_trains_lora_and_every_head_part(setup):
    cfg, m = setup
    m.train()
    b = _collate(cfg, m, [_item(0, "a red hat"), _item(1, "blue car", 2.0)])
    loss, logs = EvidenceLoss(["quality"], 0.5)(m(b["inputs"]), b["targets"])
    loss.backward()
    assert loss.item() == pytest.approx(logs["quality/mse"] + 0.5 * logs["quality/image_mse"], rel=1e-5)
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in m.heads.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in m.named_parameters() if "lora_" in n)
    m.zero_grad()


def test_token_logprobs_match_step_by_step(setup):
    _, m = setup
    m.eval()
    col = evd.CaptionCollator(m.processor, 12)
    for image in (_img(5), None):
        x, ids = col.encode("a red hat on a dog", image)
        got = evd.token_logprobs(m.backbone, x, ids)
        assert len(got) == len(ids) >= 5
        L = x["input_ids"].shape[1]
        for i in (0, len(ids) - 1):  # cut the sequence right before token i: its next-token log p must agree
            cut = {k: (v[:, :L - len(ids) + i] if v.dim() == 2 and v.shape == x["input_ids"].shape else v) for k, v in x.items()}
            with torch.no_grad():
                want = m.backbone.lm_logits(cut)[0, -1].float().log_softmax(-1)[ids[i]].item()
            assert got[i] == pytest.approx(want, abs=1e-3)


def test_missing_or_stale_evidence_is_an_error(setup):
    cfg, m = setup
    col = evd.EvidenceCollator(m.processor, cfg, TargetBuilder(["quality"]))
    col.cache["toy"] = {"toy/0": (np.array([1, 2]), np.zeros((2, 2), np.float32))}
    with pytest.raises(RuntimeError, match="do not match"):
        col([_item(0, "a red hat")])
    with pytest.raises(RuntimeError, match="no word evidence"):
        col([_item(1, "a red hat")])


def test_end_to_end_scripts(tmp_path, monkeypatch):
    """prompt_evidence.py (killed + resumed) -> 04_train.py -> predictions with the image-only score."""
    data, name = tmp_path / "data", "aigiqa20k"
    proc = data / "processed" / name
    (proc / "splits").mkdir(parents=True)
    (data / "raw").mkdir()
    rows = []
    for i in range(24):
        _img(i).save(data / "raw" / f"{i}.png")
        rows.append({"id": f"{name}/{i}", "dataset": name, "image": f"raw/{i}.png", "prompt": f"object number {i}, red",
                     "quality": 1 + i % 5, "quality_std": None})
    (proc / "annotations.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    ids = [r["id"] for r in rows]
    env = {**os.environ, "JEVIQA_DATA_ROOT": str(data), "JEVIQA_OUTPUT_ROOT": str(tmp_path / "out"), "WANDB_MODE": "disabled"}
    monkeypatch.setenv("JEVIQA_DATA_ROOT", str(data))
    sp = split_path(name, "official_seed0")
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps({"train": ids[:8], "val": ids[8:16], "test": ids[16:]}))
    ovr = OVR + ["evidence.require_check=false", "wandb.enabled=false", "data.num_workers=0", "train.mixed_precision=no",
                 "train.epochs=1", "train.grad_accum=2", "latency.num_images=2", "run_tag=t",
                 f"paths.data_root={data}", f"paths.output_root={tmp_path / 'out'}"]

    def run(script, ok=True):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *ovr], env=env, capture_output=True, text=True)
        assert (r.returncode == 0) == ok, r.stdout[-3000:] + r.stderr[-3000:]
        return r.stdout + r.stderr

    assert "prompt_evidence.py" in run("04_train.py", ok=False)
    run("prompt_evidence.py")
    (f,) = (proc / "evidence").glob("*.jsonl")
    full = f.read_text()
    lines = full.splitlines(keepends=True)
    assert len(lines) == 24
    f.write_text("".join(lines[:9]) + lines[9][:30])  # killed in the middle of a write
    run("prompt_evidence.py")
    a = {json.loads(x)["id"]: json.loads(x) for x in lines}
    b = evd.read_evidence(f)
    assert a.keys() == b.keys() and all(np.allclose(b[k][1][:, 0], a[k]["img"], atol=1e-3) for k in a)
    run("04_train.py")
    df = pd.read_csv(tmp_path / "out" / "exp05b_evidence" / "t" / "best" / "pred_test.csv")
    assert len(df) == 8 and {"quality_pred", "quality_gt", "quality_image"} <= set(df.columns)
