"""Data drift checks: is new sensor data still like the data we trained on?

For each sensor we compare a reference sample (training data) with a current
sample using two numbers:

* KS test p-value: are the two distributions different at all?
* PSI (population stability index): how big is the shift? Rule of thumb
  from credit scoring: < 0.1 stable, 0.1-0.25 moderate, > 0.25 big shift.

With thousands of rows the KS test flags even tiny, harmless differences, so
a feature only counts as drifted when PSI is also above the threshold.

Usage:
    uv run rul-drift                   # runs the three demo scenarios
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from predictive_maintenance_mlops import config
from predictive_maintenance_mlops.data import load_cmapss

PSI_THRESHOLD = 0.25
P_VALUE = 0.01


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population stability index using quantile bins of the reference."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # (almost) constant feature
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_pct = np.histogram(reference, edges)[0] / len(reference)
    cur_pct = np.histogram(current, edges)[0] / len(current)
    ref_pct = np.clip(ref_pct, 1e-6, None)
    cur_pct = np.clip(cur_pct, 1e-6, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def drift_report(
    reference: pd.DataFrame, current: pd.DataFrame, columns: list[str]
) -> dict:
    rows = []
    for col in columns:
        ref, cur = reference[col].to_numpy(), current[col].to_numpy()
        p_value = float(ks_2samp(ref, cur).pvalue)
        score = psi(ref, cur)
        rows.append(
            {
                "feature": col,
                "psi": round(score, 4),
                "ks_p_value": p_value,
                "drifted": bool(score > PSI_THRESHOLD and p_value < P_VALUE),
            }
        )
    drifted = [r["feature"] for r in rows if r["drifted"]]
    return {
        "n_reference": len(reference),
        "n_current": len(current),
        "n_features": len(columns),
        "n_drifted": len(drifted),
        "share_drifted": round(len(drifted) / len(columns), 3),
        "drifted_features": drifted,
        "retrain_recommended": len(drifted) / len(columns) >= 0.3,
        "features": rows,
    }


def simulate_sensor_fault(df: pd.DataFrame, sensor: str, offset_std: float = 2.0):
    """Shift one sensor by a few standard deviations, like a bad calibration."""
    out = df.copy()
    out[sensor] = out[sensor] + offset_std * out[sensor].std()
    return out


def scenarios(data_dir: Path) -> dict[str, dict]:
    train = load_cmapss("FD001", "train", data_dir)
    sensors = config.USED_SENSORS
    ref = train[train["unit"] <= 70]
    holdout = train[train["unit"] > 70]
    return {
        # Same engines fleet, unseen units: should be stable.
        "fd001_holdout": drift_report(ref, holdout, sensors),
        # One sensor recalibrated badly: should flag exactly that sensor.
        "sensor_11_offset": drift_report(
            ref, simulate_sensor_fault(holdout, "sensor_11"), sensors
        ),
        # FD002 runs under six operating conditions instead of one: big drift,
        # and a model trained on FD001 should not be trusted there.
        "fd002_new_conditions": drift_report(
            ref, load_cmapss("FD002", "train", data_dir), sensors
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run drift demo scenarios")
    parser.add_argument("--out", type=Path, default=config.REPORTS_DIR / "drift")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    for name, report in scenarios(config.DATA_DIR).items():
        (args.out / f"{name}.json").write_text(json.dumps(report, indent=2))
        print(
            f"{name:<22} drifted {report['n_drifted']:>2}/{report['n_features']}"
            f"  retrain={report['retrain_recommended']}"
            f"  {', '.join(report['drifted_features'][:5])}"
        )


if __name__ == "__main__":
    main()
