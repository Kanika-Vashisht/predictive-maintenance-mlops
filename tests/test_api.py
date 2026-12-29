import json

import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LinearRegression

from predictive_maintenance_mlops import api
from predictive_maintenance_mlops.config import RUL_CAP, USED_SENSORS
from predictive_maintenance_mlops.data import load_cmapss
from predictive_maintenance_mlops.features import (
    add_rul,
    build_features,
    feature_columns,
)
from predictive_maintenance_mlops.predict import Predictor

WINDOW = 5


@pytest.fixture
def client(data_dir, monkeypatch):
    df = build_features(add_rul(load_cmapss("FD001", "train", data_dir)), window=WINDOW)
    cols = feature_columns(window=WINDOW)
    model = LinearRegression().fit(df[cols], df["rul"])
    meta = {
        "model_name": "test",
        "version": "test-1",
        "trained_at": "now",
        "subset": "FD001",
        "features": cols,
        "sensors": USED_SENSORS,
        "sensor_limits": {s: [1.0, 10_000.0] for s in USED_SENSORS},
        "window": WINDOW,
        "rul_cap": RUL_CAP,
        "test_metrics": {},
    }
    # Skip loading from disk at startup; use the tiny model instead.
    monkeypatch.setattr(api, "load_predictor", lambda: Predictor(model, meta))
    with TestClient(api.app) as c:
        yield c


def readings(n: int) -> list[dict]:
    return [
        {"cycle": i, "sensors": {s: 500.0 + i * 0.1 for s in USED_SENSORS}}
        for i in range(1, n + 1)
    ]


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_predict_returns_rul_in_range(client):
    resp = client.post("/predict", json={"engine_id": "E7", "readings": readings(40)})
    assert resp.status_code == 200
    body = resp.json()
    assert 0 <= body["predicted_rul"] <= RUL_CAP
    assert body["last_cycle"] == 40
    assert body["cycles_used"] == WINDOW


def test_missing_sensor_is_rejected(client):
    bad = readings(3)
    del bad[1]["sensors"]["sensor_11"]
    resp = client.post("/predict", json={"readings": bad})
    assert resp.status_code == 422
    assert "sensor_11" in resp.json()["detail"]


def test_duplicate_cycles_rejected(client):
    r = readings(2)
    r[1]["cycle"] = 1
    assert client.post("/predict", json={"readings": r}).status_code == 422


def test_no_model_gives_503(monkeypatch):
    monkeypatch.setattr(api, "load_predictor", lambda: None)
    with TestClient(api.app) as c:
        assert c.get("/health").json()["model_loaded"] is False
        assert c.post("/predict", json={"readings": readings(2)}).status_code == 503


def test_docs_examples_are_valid_requests(client):
    schema = client.get("/openapi.json").json()
    body = schema["paths"]["/predict"]["post"]["requestBody"]["content"]
    examples = body["application/json"]["examples"]
    assert set(examples) == {"worn", "healthy"}
    for example in examples.values():
        assert client.post("/predict", json=example["value"]).status_code == 200


@pytest.mark.parametrize("value", ["0", "1e9", "NaN", "Infinity"])
def test_implausible_reading_is_rejected(client, value):
    # Built as text because NaN and Infinity aren't valid in strict JSON.
    body = json.dumps({"readings": readings(3)}).replace("500.1", value, 1)
    resp = client.post(
        "/predict", content=body, headers={"Content-Type": "application/json"}
    )
    assert resp.status_code == 422
    assert "sensor_2 is" in resp.json()["detail"]
    assert "cycle 1" in resp.json()["detail"]
