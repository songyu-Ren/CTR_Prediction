from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .store import FeatureStore, UserFeatures


DEVICE_CATEGORIES = ["desktop", "mobile", "tablet"]
REFERRER_CATEGORIES = ["direct", "search", "social", "other"]


NUMERIC_COLUMNS = [
    "impressions_7d",
    "clicks_7d",
    "ctr_7d",
    "last_active_ts",
    "hour_of_day",
]
CATEGORICAL_COLUMNS = ["device", "referrer"]
ALL_COLUMNS_ORDER = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS


@dataclass
class Context:
    hour_of_day: int
    device: str
    referrer: str


def cold_start_user_features(user_id: str) -> UserFeatures:
    now = int(time.time())
    return UserFeatures(
        user_id=user_id,
        impressions_7d=0,
        clicks_7d=0,
        ctr_7d=0.0,
        last_active_ts=now,
    )


def validate_and_normalize_context(context: Dict) -> Context:
    hour = int(context.get("hour_of_day", 0))
    hour = max(0, min(23, hour))
    device = str(context.get("device", "desktop")).lower()
    if device not in DEVICE_CATEGORIES:
        device = "desktop"
    ref = str(context.get("referrer", "other")).lower()
    if ref not in REFERRER_CATEGORIES:
        ref = "other"
    return Context(hour_of_day=hour, device=device, referrer=ref)


def encoder_metadata() -> Dict[str, List[str]]:
    return {
        "device_categories": DEVICE_CATEGORIES,
        "referrer_categories": REFERRER_CATEGORIES,
        "feature_columns": ALL_COLUMNS_ORDER,
        "numeric_columns": NUMERIC_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
    }


def build_features_df(user_id: str, context: Dict, store: FeatureStore) -> pd.DataFrame:
    """Build raw feature frame used by both training and serving.

    Returns a single-row DataFrame with fixed column order.
    """
    ctx = validate_and_normalize_context(context)
    uf = store.get_user_features(user_id)
    if uf is None:
        uf = cold_start_user_features(user_id)

    row = {
        "impressions_7d": int(uf.impressions_7d),
        "clicks_7d": int(uf.clicks_7d),
        "ctr_7d": float(uf.ctr_7d),
        "last_active_ts": int(uf.last_active_ts),
        "hour_of_day": int(ctx.hour_of_day),
        "device": ctx.device,
        "referrer": ctx.referrer,
    }

    df = pd.DataFrame([row], columns=ALL_COLUMNS_ORDER)
    # Ensure dtypes are stable
    df["impressions_7d"] = df["impressions_7d"].astype(np.int64)
    df["clicks_7d"] = df["clicks_7d"].astype(np.int64)
    df["last_active_ts"] = df["last_active_ts"].astype(np.int64)
    df["hour_of_day"] = df["hour_of_day"].astype(np.int64)
    df["ctr_7d"] = df["ctr_7d"].astype(np.float64)
    df["device"] = df["device"].astype("category")
    df["referrer"] = df["referrer"].astype("category")
    # Set category ordering to match training encoders
    df["device"] = df["device"].cat.set_categories(DEVICE_CATEGORIES)
    df["referrer"] = df["referrer"].cat.set_categories(REFERRER_CATEGORIES)
    return df


def build_offline_frame_from_events(events: pd.DataFrame, store: FeatureStore) -> pd.DataFrame:
    """Compute aggregated user features and merge with context for offline training.

    events: columns [user_id, hour_of_day, device, referrer, click]
    """
    # Aggregate per user
    agg = (
        events.groupby("user_id")["click"].agg(["count", "sum"]).rename(columns={"count": "impressions_7d", "sum": "clicks_7d"})
    )
    agg["ctr_7d"] = (agg["clicks_7d"] / agg["impressions_7d"]).replace([np.inf, np.nan], 0.0)
    # Synthetic last_active_ts: latest event index time
    now = int(time.time())
    rng = np.random.default_rng(123)
    last_active = rng.integers(now - 7 * 86400, now, size=len(agg))
    agg["last_active_ts"] = last_active
    agg.reset_index(inplace=True)

    # Persist into store as bootstrap
    for _, row in agg.iterrows():
        store.upsert_user_features(
            UserFeatures(
                user_id=str(row["user_id"]),
                impressions_7d=int(row["impressions_7d"]),
                clicks_7d=int(row["clicks_7d"]),
                ctr_7d=float(row["ctr_7d"]),
                last_active_ts=int(row["last_active_ts"]),
            )
        )

    # Return context view for training rows
    ctx_df = events[["user_id", "hour_of_day", "device", "referrer", "click"]].copy()
    # Join with per-user aggregates to create full raw features for each event
    full = ctx_df.merge(agg, on="user_id", how="left")
    full["ctr_7d"] = full["ctr_7d"].fillna(0.0)
    full["impressions_7d"] = full["impressions_7d"].fillna(0).astype(np.int64)
    full["clicks_7d"] = full["clicks_7d"].fillna(0).astype(np.int64)
    full["last_active_ts"] = full["last_active_ts"].fillna(now).astype(np.int64)
    # Order columns to match ALL_COLUMNS_ORDER and keep label
    full["device"] = full["device"].astype("category")
    full["referrer"] = full["referrer"].astype("category")
    full["device"] = full["device"].cat.set_categories(DEVICE_CATEGORIES)
    full["referrer"] = full["referrer"].cat.set_categories(REFERRER_CATEGORIES)

    raw = full[ALL_COLUMNS_ORDER].copy()
    label = full["click"].astype(np.int64)
    return raw, label