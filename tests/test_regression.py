import numpy as np
import torch

from jeviqa.engine import evaluator as ev
from jeviqa.losses import RegressionLoss


def test_regression_loss_masks_missing_tasks():
    crit = RegressionLoss(["quality", "align"])
    preds = {"quality": torch.tensor([1.0, 3.0], requires_grad=True), "align": torch.tensor([2.0, 2.0], requires_grad=True)}
    mos = torch.tensor([[2.0, float("nan")], [3.0, float("nan")]])
    loss, logs = crit(preds, {"mos": mos, "mask": ~torch.isnan(mos)})
    assert abs(float(loss) - 0.5) < 1e-6 and "align/mse" not in logs
    loss.backward()
    assert preds["quality"].grad is not None


def test_scalar_outputs_in_metrics_and_predictions(tmp_path):
    rng = np.random.default_rng(0)
    y = rng.uniform(1, 5, 50)
    res = {"tasks": ["quality"], "logits": {"quality": y + rng.normal(0, 0.1, 50)}, "mos": y[:, None],
           "soft": np.zeros((50, 1, 5)), "ids": [str(i) for i in range(50)], "datasets": ["d"] * 50}
    m = ev.compute_metrics(res)
    assert m["overall"]["quality"]["srcc"] > 0.95 and "calib_raw" not in m["overall"]["quality"]
    assert ev.calibrate(res) == {}
    df = ev.save_predictions(res, tmp_path / "p.csv")
    assert list(df.columns) == ["id", "dataset", "quality_pred", "quality_gt"]


def test_dist_loss_supervises_expected_score_only():
    from jeviqa.losses import RegressionLoss

    crit = RegressionLoss(["quality"], "l1", 5)
    z = torch.zeros(2, 5, requires_grad=True)          # uniform -> score 3
    mos = torch.tensor([[3.0], [5.0]])
    loss, logs = crit({"quality": z}, {"mos": mos, "mask": ~torch.isnan(mos)})
    assert abs(float(loss) - 1.0) < 1e-6 and "quality/l1" in logs
    loss.backward()
    assert z.grad[1, 4] < 0 < z.grad[1, 0]   # gradient descent moves mass of sample 2 towards level 5


def test_accuracy_uses_raw_probs_not_temperature(tmp_path):
    rng = np.random.default_rng(1)
    y = rng.uniform(1, 5, 80)
    z = np.stack([-(np.arange(1, 6) - v) ** 2 for v in y + rng.normal(0, 0.3, 80)])
    res = {"tasks": ["quality"], "logits": {"quality": z}, "mos": y[:, None], "soft": np.full((80, 1, 5), 0.2),
           "ids": [str(i) for i in range(80)], "datasets": ["d"] * 80}
    raw, cal = ev.compute_metrics(res), ev.compute_metrics(res, {"quality": 5.0})
    assert raw["overall"]["quality"]["srcc"] == cal["overall"]["quality"]["srcc"]
    assert "with_T" in cal["overall"]["quality"] and "calib_T" in cal["overall"]["quality"]
    df = ev.save_predictions(res, tmp_path / "p.csv", {"quality": 5.0})
    mu = (np.exp(z) / np.exp(z).sum(1, keepdims=True) * np.arange(1, 6)).sum(1)
    assert np.allclose(df["quality_pred"], mu) and "quality_logit5" in df


def test_paired_bootstrap_detects_better_predictor():
    from jeviqa.metrics import paired_bootstrap

    rng = np.random.default_rng(0)
    y = rng.uniform(1, 5, 400)
    noisy, good = y + rng.normal(0, 1.0, 400), y + rng.normal(0, 0.3, 400)
    r = paired_bootstrap(noisy, good, y, reps=200)
    assert r["srcc"]["lo"] > 0 and r["plcc"]["lo"] > 0
    same = paired_bootstrap(good, good, y, reps=50)
    assert same["srcc"]["diff"] == same["srcc"]["lo"] == same["srcc"]["hi"] == 0
