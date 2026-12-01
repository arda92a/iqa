import numpy as np
import pytest

from jeviqa.data.soft_labels import gaussian_soft_label, normalize_mos
from jeviqa.metrics import calibration_metrics, regression_metrics


@pytest.mark.parametrize("mu", [1.0, 2.3, 3.0, 4.9])
def test_soft_label_valid(mu):
    p = gaussian_soft_label(mu, 0.5, 5)
    assert p.shape == (5,) and abs(p.sum() - 1) < 1e-5 and (p >= 0).all()
    assert p.argmax() == int(np.clip(np.rint(mu), 1, 5)) - 1


def test_normalize():
    assert normalize_mos(0, 0, 5) == 1.0 and normalize_mos(5, 0, 5) == 5.0


def test_regression_metrics_perfect():
    x = np.linspace(1, 5, 50)
    m = regression_metrics(x, x * 2 + 1)
    assert m["srcc"] > 0.999 and m["plcc"] > 0.999


def test_calibration_metrics():
    rng = np.random.default_rng(0)
    gt = rng.uniform(1, 5, 200)
    probs = np.stack([gaussian_soft_label(g, 0.5) for g in gt])
    m = calibration_metrics(probs, gt, probs)
    assert m["coverage@90"] > 0.9 and m["kl_soft"] < 1e-6
