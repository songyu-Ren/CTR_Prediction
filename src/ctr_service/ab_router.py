from __future__ import annotations

import hashlib
from typing import Tuple


def stable_bucket(user_id: str, salt: str) -> int:
    key = f"{user_id}:{salt}".encode("utf-8")
    h = hashlib.sha256(key).hexdigest()
    # Use first 8 hex chars for speed; mod 100 for bucket 0-99
    val = int(h[:8], 16)
    return val % 100


def choose_model(user_id: str, salt: str, pct_B: int, model_B_loaded: bool) -> Tuple[str, int]:
    bucket = stable_bucket(user_id, salt)
    if model_B_loaded and 0 <= bucket < max(0, min(100, pct_B)):
        return "B", bucket
    return "A", bucket