from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import List, Optional

import yaml


@dataclass
class AppSettings:
    host: str = "0.0.0.0"
    port: int = 8001
    env: str = "dev"


@dataclass
class PathSettings:
    model_A: str = "artifacts/model_A.joblib"
    model_B: str = "artifacts/model_B.joblib"
    metadata: str = "artifacts/metadata.json"
    store_db: str = "artifacts/store.db"
    pred_log: str = "artifacts/predictions.log.csv"


@dataclass
class ABSettings:
    pct_B: int = 20
    salt: str = "cursor-ctr-salt"


@dataclass
class TrainingSettings:
    seed: int = 42
    n_samples: int = 20000
    calibrate_method: str = "isotonic"
    train_model_B: bool = True


@dataclass
class MonitoringSettings:
    enable: bool = True
    latency_buckets: List[float] = (
        0.005,
        0.01,
        0.025,
        0.05,
        0.1,
        0.25,
        0.5,
        1.0,
        2.0,
    )
    prob_buckets_step: float = 0.05


@dataclass
class Settings:
    app: AppSettings = field(default_factory=AppSettings)
    paths: PathSettings = field(default_factory=PathSettings)
    ab: ABSettings = field(default_factory=ABSettings)
    training: TrainingSettings = field(default_factory=TrainingSettings)
    monitoring: MonitoringSettings = field(default_factory=MonitoringSettings)

    @staticmethod
    def load(path: Optional[str] = None) -> "Settings":
        cfg_path = path or os.environ.get("CTR_SETTINGS", "config/settings.yaml")
        with open(cfg_path, "r") as f:
            raw = yaml.safe_load(f) or {}

        def _section(name: str, cls):
            data = raw.get(name, {})
            return cls(**data)

        settings = Settings(
            app=_section("app", AppSettings),
            paths=_section("paths", PathSettings),
            ab=_section("ab", ABSettings),
            training=_section("training", TrainingSettings),
            monitoring=_section("monitoring", MonitoringSettings),
        )
        # Ensure artifacts dir exists
        artifacts_dir = os.path.dirname(settings.paths.metadata) or "artifacts"
        if artifacts_dir and not os.path.exists(artifacts_dir):
            os.makedirs(artifacts_dir, exist_ok=True)
        return settings

    def to_json(self) -> str:
        return json.dumps(
            {
                "app": self.app.__dict__,
                "paths": self.paths.__dict__,
                "ab": self.ab.__dict__,
                "training": self.training.__dict__,
                "monitoring": {
                    "enable": self.monitoring.enable,
                    "latency_buckets": list(self.monitoring.latency_buckets),
                    "prob_buckets_step": self.monitoring.prob_buckets_step,
                },
            }
        )