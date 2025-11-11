import os
from typing import Dict

from fastapi.testclient import TestClient

from src.ctr_service.settings import Settings
from src.ctr_service.api import app
from src.ctr_service.train import train_and_save


def setup_module(module):
    settings = Settings.load()
    # Train artifacts if not present
    if not os.path.exists(settings.paths.model_A):
        train_and_save(settings)


def test_health_endpoint():
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert "env" in data
    assert "models" in data
    assert "store" in data


def test_predict_endpoint():
    client = TestClient(app)
    payload: Dict = {
        "user_id": "u123",
        "context": {"hour_of_day": 13, "device": "mobile", "referrer": "search"},
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert 0.0 <= data["prob"] <= 1.0
    assert data["model"] in {"A", "B"}
    assert data["features_used"] > 0


def test_metrics_endpoint():
    client = TestClient(app)
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "ctr_requests_total" in resp.text