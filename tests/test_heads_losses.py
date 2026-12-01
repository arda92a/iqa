import pytest
import torch

from jeviqa.losses import JevLoss
from jeviqa.models.calibration import fit_temperature
from jeviqa.models.heads import POOLINGS, DecisionHead, logits_to_outputs, masked_last


def _batch(B=4, L=12, D=64):
    h = torch.randn(B, L, D)
    mask = torch.ones(B, L, dtype=torch.long)
    mask[0, :5] = 0  # left padding
    return h, mask


def test_masked_last_left_padding():
    h, mask = _batch()
    assert torch.equal(masked_last(h, mask), h[:, -1])


@pytest.mark.parametrize("pooling", POOLINGS)
def test_head_shapes(pooling):
    h, mask = _batch()
    head = DecisionHead(64, 5, pooling=pooling, proj_dim=32, hidden_dim=32, num_attn_heads=4)
    z = head(h, mask)
    assert z.shape == (4, 5)
    out = logits_to_outputs(z, torch.arange(1, 6.0))
    assert ((out["score"] >= 1) & (out["score"] <= 5)).all()


def test_loss_backward_with_masked_task():
    h, mask = _batch(B=6)
    heads = torch.nn.ModuleDict({t: DecisionHead(64, 5, proj_dim=32, hidden_dim=32, num_attn_heads=4)
                                 for t in ("quality", "align")})
    logits = {t: m(h, mask) for t, m in heads.items()}
    mos = torch.tensor([[1.5, float("nan")], [2.0, float("nan")], [3.1, float("nan")],
                        [4.2, float("nan")], [4.9, float("nan")], [2.5, float("nan")]])
    soft = torch.softmax(torch.randn(6, 2, 5), -1)
    loss, logs = JevLoss(["quality", "align"])(logits, {"mos": mos, "soft": soft, "mask": ~torch.isnan(mos)})
    loss.backward()
    assert torch.isfinite(loss) and "quality/kl" in logs and "align/kl" not in logs
    assert heads["align"].mlp[-1].weight.grad is not None  # graph kept for DDP


def test_temperature_recovers_scale():
    torch.manual_seed(0)
    true = torch.randn(500, 5)
    y = torch.softmax(true, -1).numpy()
    T = fit_temperature((true * 3).numpy(), y)
    assert abs(T - 3) < 0.1
