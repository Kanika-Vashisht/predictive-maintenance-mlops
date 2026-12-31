import json
import shutil

import pytest

from predictive_maintenance_mlops import retraining, train
from predictive_maintenance_mlops.config import SENSOR_COLS
from predictive_maintenance_mlops.data import load_cmapss, stack_engines


@pytest.fixture(scope="module")
def two_fleets(data_dir, tmp_path_factory):
    """FD001 plus an "FD003" whose sensors all read higher, like a new fleet."""
    root = tmp_path_factory.mktemp("fleets")
    shutil.copytree(data_dir / "FD001", root / "FD001")
    new = load_cmapss("FD001", "train", data_dir)
    new[SENSOR_COLS] += 20
    (root / "FD003").mkdir()
    new.to_csv(root / "FD003" / "train_FD003.txt", sep=" ", header=False, index=False)
    return root


@pytest.fixture(scope="module")
def current(two_fleets, tmp_path_factory):
    models_dir = tmp_path_factory.mktemp("current")
    train.run(data_dir=two_fleets, models_dir=models_dir, use_mlflow=False)
    return models_dir


def test_stacked_engines_keep_separate_ids(two_fleets):
    a, b = (load_cmapss(s, "train", two_fleets) for s in ("FD001", "FD003"))
    both = stack_engines([a, b])
    assert both["unit"].nunique() == a["unit"].nunique() + b["unit"].nunique()
    assert not both.duplicated(["unit", "cycle"]).any()


def test_drift_only_for_engines_the_model_has_not_learned_from(two_fleets, current):
    known = retraining.trained_on(current)
    assert known == ["FD001"]
    assert not retraining.check_drift(known, "FD001", two_fleets)["drifted_features"]
    assert retraining.check_drift(known, "FD003", two_fleets)["retrain_recommended"]


def test_retraining_learns_from_new_engines(two_fleets, current, tmp_path):
    learn, holdout = retraining.split_new_engines("FD003", two_fleets)
    assert set(learn["unit"]).isdisjoint(holdout["unit"])

    metadata = retraining.train_candidate(
        ["FD001"], "FD003", two_fleets, tmp_path, use_mlflow=False
    )
    assert metadata["trained_on"] == ["FD001", "FD003"]

    result = retraining.compare(current, tmp_path, holdout)
    assert result["candidate_new"] < result["current_new"]


def test_same_model_is_not_promoted(two_fleets, current):
    _, holdout = retraining.split_new_engines("FD003", two_fleets)
    assert not retraining.compare(current, current, holdout)["promote"]


@pytest.mark.parametrize(("old_rmse", "promote"), [(10.4, True), (12.0, False)])
def test_candidate_must_not_forget_old_engines(
    tmp_path, monkeypatch, old_rmse, promote
):
    for name, value in (("current", 10.0), ("candidate", old_rmse)):
        (tmp_path / name).mkdir()
        metadata = {"test_metrics": {"rmse": value}}
        (tmp_path / name / "metadata.json").write_text(json.dumps(metadata))
    errors = {"current": 20.0, "candidate": 10.0}
    monkeypatch.setattr(retraining, "error_on_engines", lambda d, _: errors[d.name])
    result = retraining.compare(tmp_path / "current", tmp_path / "candidate", None)
    assert result["promote"] is promote


def test_no_model_yet(tmp_path):
    assert retraining.trained_on(tmp_path) == []
