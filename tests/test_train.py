from predictive_maintenance_mlops import train
from predictive_maintenance_mlops.config import RUL_CAP, USED_SENSORS
from predictive_maintenance_mlops.data import load_cmapss
from predictive_maintenance_mlops.predict import Predictor


def test_saved_model_can_be_loaded_and_checks_its_input(data_dir, tmp_path):
    metadata = train.run(data_dir=data_dir, models_dir=tmp_path, use_mlflow=False)
    assert set(metadata["sensor_limits"]) == set(USED_SENSORS)

    predictor = Predictor.from_dir(tmp_path)
    engine = load_cmapss("FD001", "test", data_dir).query("unit == 1")
    assert predictor.implausible_readings(engine) == []
    assert 0 <= predictor.predict_history(engine) <= RUL_CAP

    dead_sensor = engine.assign(sensor_11=0.0)
    problems = predictor.implausible_readings(dead_sensor)
    assert len(problems) == len(engine)
    assert "sensor_11 is 0" in problems[0]
