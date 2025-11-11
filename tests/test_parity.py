import os
from typing import Dict

import joblib
import numpy as np
import pandas as pd

from src.ctr_service.settings import Settings
from src.ctr_service.store import FeatureStore
from src.ctr_service.features import build_features_df, encoder_metadata, ALL_COLUMNS_ORDER


def setup_module(module):
    # Ensure artifacts exist by running training if needed
    settings = Settings.load()
    if not os.path.exists(settings.paths.model_A):
        from src.ctr_service.train import train_and_save

        train_and_save(settings)


def test_feature_parity_columns_and_order():
    settings = Settings.load()
    store = FeatureStore(settings.paths.store_db)
    store.connect()
    user_id = "u12345"
    context: Dict = {"hour_of_day": 13, "device": "mobile", "referrer": "search"}
    df = build_features_df(user_id, context, store)

    assert list(df.columns) == ALL_COLUMNS_ORDER
    meta = encoder_metadata()
    assert meta["feature_columns"] == ALL_COLUMNS_ORDER


def test_model_accepts_online_features():
    settings = Settings.load()
    model = joblib.load(settings.paths.model_A)
    store = FeatureStore(settings.paths.store_db)
    store.connect()
    df = build_features_df("u999", {"hour_of_day": 10, "device": "desktop", "referrer": "direct"}, store)
    proba = float(model.predict_proba(df)[:, 1][0])
    assert 0.0 <= proba <= 1.0