from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.calibration import CalibratedClassifierCV

from .features import (
    build_offline_frame_from_events,
    encoder_metadata,
    DEVICE_CATEGORIES,
    REFERRER_CATEGORIES,
    ALL_COLUMNS_ORDER,
    NUMERIC_COLUMNS,
    CATEGORICAL_COLUMNS,
)
from .settings import Settings
from .store import FeatureStore


def _generate_synthetic(settings: Settings) -> pd.DataFrame:
    rng = np.random.default_rng(settings.training.seed)
    n = settings.training.n_samples
    users = [f"u{rng.integers(1, 5000)}" for _ in range(n)]
    hour = rng.integers(0, 24, size=n)
    device = rng.choice(DEVICE_CATEGORIES, size=n, p=[0.4, 0.5, 0.1])
    referrer = rng.choice(REFERRER_CATEGORIES, size=n, p=[0.2, 0.5, 0.2, 0.1])

    # Base CTR by device/referrer
    base_device = {"desktop": 0.03, "mobile": 0.05, "tablet": 0.04}
    base_ref = {"direct": 0.02, "search": 0.06, "social": 0.04, "other": 0.03}
    # Hourly lift (e.g., daytime higher)
    hour_lift = np.clip((hour - 8) / 24.0, -0.05, 0.05)
    # User heterogeneity
    user_effect = rng.normal(0.0, 0.015, size=n)

    p = np.clip(
        np.array([base_device[d] for d in device])
        + np.array([base_ref[r] for r in referrer])
        + hour_lift
        + user_effect,
        0.001,
        0.99,
    )
    clicks = rng.binomial(1, p)

    df = pd.DataFrame(
        {
            "user_id": users,
            "hour_of_day": hour,
            "device": device,
            "referrer": referrer,
            "click": clicks,
        }
    )
    return df


def _build_pipeline() -> Pipeline:
    numeric_transformer = Pipeline(steps=[("scaler", StandardScaler())])
    categorical_transformer = Pipeline(
        steps=[
            (
                "onehot",
                OneHotEncoder(
                    categories=[DEVICE_CATEGORIES, REFERRER_CATEGORIES],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_COLUMNS),
            ("cat", categorical_transformer, CATEGORICAL_COLUMNS),
        ]
    )

    lr = LogisticRegression(max_iter=1000)
    pipe = Pipeline(steps=[("pre", preprocessor), ("clf", lr)])
    return pipe


def train_and_save(settings: Settings) -> Dict[str, str]:
    # Ensure artifacts directory exists
    os.makedirs(os.path.dirname(settings.paths.metadata) or "artifacts", exist_ok=True)

    store = FeatureStore(settings.paths.store_db)
    store.connect()

    events = _generate_synthetic(settings)
    raw, y = build_offline_frame_from_events(events, store)

    X_train, X_val, y_train, y_val = train_test_split(raw, y, test_size=0.2, random_state=42)

    pipe_A = _build_pipeline()
    pipe_A.fit(X_train, y_train)

    # Calibrate probabilities
    calibrator_A = CalibratedClassifierCV(estimator=pipe_A, method=settings.training.calibrate_method, cv=3)
    calibrator_A.fit(X_train, y_train)

    # Evaluate
    probs_A = calibrator_A.predict_proba(X_val)[:, 1]
    auc_A = roc_auc_score(y_val, probs_A)

    # Save model A
    joblib.dump(calibrator_A, settings.paths.model_A)

    saved = {"model_A": settings.paths.model_A}

    calibrator_B = None
    auc_B = None
    if settings.training.train_model_B:
        pipe_B = _build_pipeline()
        # Slightly different regularization via class weight influence or C param
        pipe_B.set_params(clf__C=0.5)
        calibrator_B = CalibratedClassifierCV(estimator=pipe_B, method=settings.training.calibrate_method, cv=3)
        calibrator_B.fit(X_train, y_train)
        probs_B = calibrator_B.predict_proba(X_val)[:, 1]
        auc_B = roc_auc_score(y_val, probs_B)
        joblib.dump(calibrator_B, settings.paths.model_B)
        saved["model_B"] = settings.paths.model_B

    # Write metadata
    meta = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "features": ALL_COLUMNS_ORDER,
        "encoder": encoder_metadata(),
        "versions": {
            "python": f"{os.sys.version_info.major}.{os.sys.version_info.minor}.{os.sys.version_info.micro}",
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "metrics": {"auc_A": auc_A, "auc_B": auc_B},
        "params": {
            "calibrate_method": settings.training.calibrate_method,
            "train_model_B": settings.training.train_model_B,
        },
    }
    with open(settings.paths.metadata, "w") as f:
        json.dump(meta, f, indent=2)

    store.close()
    return saved


def main() -> None:
    settings = Settings.load()
    train_and_save(settings)


if __name__ == "__main__":
    main()