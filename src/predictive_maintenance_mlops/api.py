"""REST API for RUL predictions.

Run locally:
    uv run uvicorn predictive_maintenance_mlops.api:app --reload
"""

import logging
from contextlib import asynccontextmanager
from typing import Annotated

import pandas as pd
from fastapi import Body, FastAPI, HTTPException
from pydantic import BaseModel, Field

from predictive_maintenance_mlops.config import USED_SENSORS
from predictive_maintenance_mlops.predict import Predictor, load_predictor

log = logging.getLogger("rul-api")
state: dict[str, Predictor | None] = {"predictor": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load once at startup, not per request.
    try:
        state["predictor"] = load_predictor()
    except Exception:  # keep the API up so /health can report the problem
        log.exception("Could not load model")
    if state["predictor"] is None:
        log.warning("No model loaded, /predict will return 503")
    yield


app = FastAPI(
    title="Turbofan RUL API",
    description="Predicts remaining useful life of a turbofan engine from "
    "its recent sensor readings (NASA C-MAPSS FD001).",
    version="0.1.0",
    lifespan=lifespan,
)


class CycleReading(BaseModel):
    cycle: int = Field(ge=1)
    sensors: dict[str, float] = Field(
        description="Sensor readings keyed by name, e.g. {'sensor_2': 642.3}"
    )


class PredictRequest(BaseModel):
    engine_id: str | None = None
    readings: list[CycleReading] = Field(min_length=1, max_length=1000)


class PredictResponse(BaseModel):
    engine_id: str | None
    predicted_rul: float
    last_cycle: int
    cycles_used: int
    model_version: str


def _example(engine_id: str, cycles: dict[int, list[float]]) -> dict:
    return {
        "engine_id": engine_id,
        "readings": [
            {"cycle": c, "sensors": dict(zip(USED_SENSORS, values, strict=True))}
            for c, values in cycles.items()
        ],
    }


# Shown in the /docs page. Real readings from the FD001 test set, shortened to
# three cycles, so the result differs a little from using the full history.
# fmt: off
EXAMPLES = {
    "worn": {
        "summary": "Worn engine (7 cycles left)",
        "value": _example("unit-34", {
            201: [643.36, 1599.05, 1432.95, 551.79, 2388.24, 9042.65, 48.12,
                  519.98, 2388.3, 8124.67, 8.5049, 396.0, 38.42, 23.112],
            202: [643.57, 1601.72, 1426.98, 551.43, 2388.24, 9043.08, 48.11,
                  519.93, 2388.24, 8124.0, 8.4705, 394.0, 38.36, 23.1924],
            203: [643.74, 1600.38, 1427.49, 551.77, 2388.29, 9036.27, 48.13,
                  519.44, 2388.25, 8122.11, 8.5158, 397.0, 38.62, 23.0641],
        }),
    },
    "healthy": {
        "summary": "Healthy engine (112 cycles left)",
        "value": _example("unit-1", {
            29: [641.95, 1587.15, 1398.11, 554.15, 2388.08, 9046.11, 47.42,
                 522.39, 2388.07, 8133.13, 8.4212, 392.0, 39.02, 23.3621],
            30: [642.79, 1585.72, 1400.97, 554.1, 2388.09, 9047.45, 47.4,
                 521.78, 2388.1, 8134.79, 8.411, 391.0, 39.09, 23.4069],
            31: [642.58, 1581.22, 1398.91, 554.42, 2388.08, 9056.4, 47.23,
                 521.79, 2388.06, 8130.11, 8.4024, 393.0, 38.81, 23.3552],
        }),
    },
}
# fmt: on


def get_predictor() -> Predictor:
    predictor = state["predictor"]
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return predictor


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": state["predictor"] is not None}


@app.get("/model")
def model_info() -> dict:
    meta = get_predictor().metadata
    keys = ("model_name", "version", "trained_at", "subset", "window", "rul_cap")
    return {k: meta[k] for k in keys} | {"test_metrics": meta["test_metrics"]}


@app.post("/predict", response_model=PredictResponse)
def predict(
    req: Annotated[PredictRequest, Body(openapi_examples=EXAMPLES)],
) -> PredictResponse:
    predictor = get_predictor()

    cycles = [r.cycle for r in req.readings]
    if len(set(cycles)) != len(cycles):
        raise HTTPException(status_code=422, detail="Duplicate cycle numbers")

    missing = sorted(
        {s for r in req.readings for s in USED_SENSORS if s not in r.sensors}
    )
    if missing:
        raise HTTPException(
            status_code=422, detail=f"Missing sensors: {', '.join(missing)}"
        )

    history = pd.DataFrame(
        [
            {"cycle": r.cycle, **{s: r.sensors[s] for s in USED_SENSORS}}
            for r in req.readings
        ]
    )
    problems = predictor.implausible_readings(history)
    if problems:
        shown = "; ".join(problems[:3])
        more = f" (and {len(problems) - 3} more)" if len(problems) > 3 else ""
        raise HTTPException(
            status_code=422, detail=f"Implausible readings: {shown}{more}"
        )

    rul = predictor.predict_history(history)
    return PredictResponse(
        engine_id=req.engine_id,
        predicted_rul=round(rul, 1),
        last_cycle=max(cycles),
        cycles_used=min(len(cycles), predictor.window),
        model_version=predictor.metadata["version"],
    )
