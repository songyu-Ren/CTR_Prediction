from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Dict, Optional


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS user_features (
    user_id TEXT PRIMARY KEY,
    impressions_7d INTEGER NOT NULL,
    clicks_7d INTEGER NOT NULL,
    ctr_7d REAL NOT NULL,
    last_active_ts INTEGER NOT NULL
);
"""


@dataclass
class UserFeatures:
    user_id: str
    impressions_7d: int
    clicks_7d: int
    ctr_7d: float
    last_active_ts: int


class FeatureStore:
    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self.conn: Optional[sqlite3.Connection] = None

    def connect(self) -> None:
        self.conn = sqlite3.connect(self.db_path, isolation_level=None, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self._migrate()

    def _migrate(self) -> None:
        assert self.conn is not None
        self.conn.executescript(SCHEMA_SQL)

    def close(self) -> None:
        if self.conn:
            self.conn.close()
            self.conn = None

    def upsert_user_features(self, uf: UserFeatures) -> None:
        assert self.conn is not None
        self.conn.execute(
            """
            INSERT INTO user_features (user_id, impressions_7d, clicks_7d, ctr_7d, last_active_ts)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                impressions_7d=excluded.impressions_7d,
                clicks_7d=excluded.clicks_7d,
                ctr_7d=excluded.ctr_7d,
                last_active_ts=excluded.last_active_ts
            """,
            (
                uf.user_id,
                uf.impressions_7d,
                uf.clicks_7d,
                uf.ctr_7d,
                uf.last_active_ts,
            ),
        )

    def get_user_features(self, user_id: str) -> Optional[UserFeatures]:
        assert self.conn is not None
        cur = self.conn.execute(
            "SELECT user_id, impressions_7d, clicks_7d, ctr_7d, last_active_ts FROM user_features WHERE user_id = ?",
            (user_id,),
        )
        row = cur.fetchone()
        if not row:
            return None
        return UserFeatures(
            user_id=row[0],
            impressions_7d=int(row[1]),
            clicks_7d=int(row[2]),
            ctr_7d=float(row[3]),
            last_active_ts=int(row[4]),
        )

    def count_users(self) -> int:
        assert self.conn is not None
        cur = self.conn.execute("SELECT COUNT(*) FROM user_features")
        (n,) = cur.fetchone()
        return int(n)