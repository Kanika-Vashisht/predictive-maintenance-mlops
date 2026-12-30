import numpy as np
import pandas as pd

from predictive_maintenance_mlops.monitoring import drift_report, psi


def test_psi_small_for_same_distribution_and_large_for_shift():
    rng = np.random.default_rng(1)
    ref = rng.normal(0, 1, 5000)
    assert psi(ref, rng.normal(0, 1, 5000)) < 0.05
    assert psi(ref, rng.normal(2, 1, 5000)) > 0.25


def test_drift_report_flags_only_the_shifted_feature():
    rng = np.random.default_rng(2)
    ref = pd.DataFrame({"a": rng.normal(0, 1, 3000), "b": rng.normal(5, 1, 3000)})
    cur = ref.copy()
    cur["b"] = cur["b"] + 3
    report = drift_report(ref, cur, ["a", "b"])
    assert report["drifted_features"] == ["b"]
    assert report["share_drifted"] == 0.5
