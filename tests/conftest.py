"""Small synthetic C-MAPSS files so tests run without the real dataset (CI)."""

import numpy as np
import pytest

from predictive_maintenance_mlops.config import SENSOR_COLS


def _engine_rows(unit: int, n_cycles: int, rng: np.random.Generator) -> list[str]:
    rows = []
    for cycle in range(1, n_cycles + 1):
        wear = cycle / n_cycles
        settings = [0.001, -0.0002, 100.0]
        sensors = [
            500 + i * 10 + 5 * wear * (i % 3) + rng.normal(0, 0.1)
            for i, _ in enumerate(SENSOR_COLS)
        ]
        values = [unit, cycle, *settings, *sensors]
        # The real files end every line with two spaces.
        rows.append(
            " ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in values)
            + "  "
        )
    return rows


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    rng = np.random.default_rng(0)
    root = tmp_path_factory.mktemp("raw")
    sub = root / "FD001"
    sub.mkdir()

    train, test, rul = [], [], []
    for unit in range(1, 11):
        train += _engine_rows(unit, 120 + unit * 5, rng)
    for unit in range(1, 6):
        full = 130 + unit * 5
        cut = 60 + unit * 4
        test += _engine_rows(unit, full, rng)[:cut]
        rul.append(str(full - cut))

    (sub / "train_FD001.txt").write_text("\n".join(train) + "\n")
    (sub / "test_FD001.txt").write_text("\n".join(test) + "\n")
    (sub / "RUL_FD001.txt").write_text("\n".join(rul) + "\n")
    return root
