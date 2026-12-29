"""The pixel limits in the config must really change what the model sees (they were once silently ignored)."""
import pytest
from omegaconf import OmegaConf
from PIL import Image
from transformers import AutoProcessor

from jeviqa import models
from jeviqa.config import load_config
from jeviqa.models.backbone import VLMBackbone, check_pixel_limits

TINY = "optimum-internal-testing/tiny-random-qwen2.5-vl"


def _tokens(exp, side):
    b = VLMBackbone(load_config([f"experiment={exp}", f"model.name_or_path={TINY}", "model.dtype=float32"]).model)
    x = b.processor(text=["<|vision_start|><|image_pad|><|vision_end|>"], images=[Image.new("RGB", (side, side))],
                    return_tensors="pt")
    return int((x["input_ids"] == b.processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")).sum())


def test_lowres_shrinks_and_exp02_does_not():
    assert _tokens("exp02_linear_mse", 1024) == 1369 and _tokens("exp04_lowres", 1024) == 484
    assert _tokens("exp02_linear_mse", 512) == _tokens("exp04_lowres", 512) == 324


def test_ignored_limits_raise():
    with pytest.raises(RuntimeError, match="ignores pixel limits"):
        check_pixel_limits(AutoProcessor.from_pretrained(TINY, max_pixels=12845056), 3136, 401408)


@pytest.mark.parametrize("new", [False, True])
def test_old_checkpoints_keep_their_real_resolution(tmp_path, monkeypatch, new):
    cfg = load_config(["experiment=exp04_lowres"])
    if not new:
        del cfg.model.pixel_limits_enforced
    OmegaConf.save(cfg, tmp_path / "config.yaml")
    seen = {}

    def stop(c):
        seen["max"] = c.model.max_pixels
        raise KeyboardInterrupt

    monkeypatch.setattr(models, "build_model", stop)
    with pytest.raises(KeyboardInterrupt):
        models.load_model(tmp_path)
    assert seen["max"] == (401408 if new else 12845056)
