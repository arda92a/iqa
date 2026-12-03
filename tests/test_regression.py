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
