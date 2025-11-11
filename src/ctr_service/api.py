from __future__ import annotations

import csv
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Response, status
from pydantic import BaseModel, Field

from .ab_router import choose_model
from .features import build_features_df
from .monitoring import Metrics
from .settings import Settings
from .store import FeatureStore


class ContextModel(BaseModel):
    hour_of_day: int = Field(ge=0, le=23)
    device: str
    referrer: str


class PredictRequest(BaseModel):
    user_id: str
    context: ContextModel


class PredictResponse(BaseModel):
    prob: float
    model: str
    features_used: int


def _append_csv(path: str, row: Dict[str, Any]) -> None:
    exists = os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["timestamp", "user_id", "model", "prob", "route_bucket", "status"],
        )
        if not exists:
            writer.writeheader()
        writer.writerow(row)


settings = Settings.load()
metrics = Metrics(latency_buckets=list(settings.monitoring.latency_buckets), prob_buckets_step=settings.monitoring.prob_buckets_step)
store = FeatureStore(settings.paths.store_db)
store.connect()

model_A: Optional[Any] = None
model_B: Optional[Any] = None
model_A_loaded = False
model_B_loaded = False

def _load_models() -> None:
    global model_A, model_B, model_A_loaded, model_B_loaded
    try:
        model_A = joblib.load(settings.paths.model_A)
        model_A_loaded = True
        metrics.model_loaded.labels(model="A").set(1)
    except Exception:
        model_A = None
        model_A_loaded = False
        metrics.model_loaded.labels(model="A").set(0)
    try:
        if os.path.exists(settings.paths.model_B):
            model_B = joblib.load(settings.paths.model_B)
            model_B_loaded = True
            metrics.model_loaded.labels(model="B").set(1)
        else:
            model_B = None
            model_B_loaded = False
            metrics.model_loaded.labels(model="B").set(0)
    except Exception:
        model_B = None
        model_B_loaded = False
        metrics.model_loaded.labels(model="B").set(0)


_load_models()

app = FastAPI()


@app.get("/health")
def health() -> Dict[str, Any]:
    status_map = {
        "env": settings.app.env,
        "models": {"A": model_A_loaded, "B": model_B_loaded},
        "store": {"connected": store.conn is not None, "users": store.count_users()},
        "warnings": [],
    }
    if not model_A_loaded:
        status_map["warnings"].append("model_A is not loaded; predictions unavailable")
    if not model_B_loaded:
        status_map["warnings"].append("model_B absent or failed; routing 100% to A")
    return status_map


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, response: Response) -> PredictResponse:
    t0 = time.perf_counter()
    endpoint = "/predict"
    try:
        if not model_A_loaded:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
            metrics.requests_total.labels(endpoint=endpoint, method="POST", status=str(response.status_code)).inc()
            metrics.request_latency_seconds.labels(endpoint=endpoint).observe(time.perf_counter() - t0)
            return PredictResponse(prob=0.0, model="A", features_used=0)

        model_choice, bucket = choose_model(
            req.user_id, settings.ab.salt, settings.ab.pct_B, model_B_loaded
        )
        chosen = model_A if model_choice == "A" else model_B
        metrics.route_total.labels(model=model_choice).inc()

        df = build_features_df(req.user_id, req.context.model_dump(), store)
        # Predict
        proba = float(chosen.predict_proba(df)[:, 1][0])
        metrics.pred_prob.observe(proba)

        response.status_code = status.HTTP_200_OK
        metrics.requests_total.labels(endpoint=endpoint, method="POST", status=str(response.status_code)).inc()
        metrics.request_latency_seconds.labels(endpoint=endpoint).observe(time.perf_counter() - t0)

        _append_csv(
            settings.paths.pred_log,
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "user_id": req.user_id,
                "model": model_choice,
                "prob": proba,
                "route_bucket": bucket,
                "status": response.status_code,
            },
        )
        return PredictResponse(prob=proba, model=model_choice, features_used=len(df.columns))
    except Exception:
        response.status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
        metrics.requests_total.labels(endpoint=endpoint, method="POST", status=str(response.status_code)).inc()
        metrics.request_latency_seconds.labels(endpoint=endpoint).observe(time.perf_counter() - t0)
        _append_csv(
            settings.paths.pred_log,
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "user_id": req.user_id,
                "model": "A",
                "prob": 0.0,
                "route_bucket": -1,
                "status": response.status_code,
            },
        )
        return PredictResponse(prob=0.0, model="A", features_used=0)


@app.get("/metrics")
def metrics_exposition() -> Response:
    data = metrics.exposition()
    return Response(content=data, media_type="text/plain; version=0.0.4; charset=utf-8")