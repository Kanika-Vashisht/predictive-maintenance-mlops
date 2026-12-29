import math

import pytest

from predictive_maintenance_mlops.metrics import mae, nasa_score, rmse


def test_perfect_prediction():
    y = [10, 20, 30]
    assert rmse(y, y) == 0
    assert mae(y, y) == 0
    assert nasa_score(y, y) == 0


def test_rmse_simple_case():
    assert rmse([0, 0], [3, 4]) == pytest.approx(math.sqrt(12.5))


def test_nasa_score_punishes_late_predictions_more():
    true = [50]
    early = nasa_score(true, [40])  # predicted failure 10 cycles too early
    late = nasa_score(true, [60])  # 10 cycles too late
    assert late > early
    assert late == pytest.approx(math.e - 1)
    assert early == pytest.approx(math.exp(10 / 13) - 1)
