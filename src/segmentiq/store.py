"""SQLite store for segmentation runs, segment profiles, and per-customer CLV."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

_SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS runs (
    run_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    config     TEXT NOT NULL,
    cluster_method TEXT, best_k INTEGER, projection TEXT
);

CREATE TABLE IF NOT EXISTS segments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES runs(run_id),
    segment INTEGER, name TEXT, n_customers INTEGER,
    recency_days REAL, frequency REAL, monetary REAL,
    predicted_clv REAL, persona TEXT
);

CREATE TABLE IF NOT EXISTS customers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES runs(run_id),
    customer_id TEXT, segment INTEGER, rfm_tier TEXT,
    recency_days REAL, frequency INTEGER, monetary REAL,
    predicted_clv REAL, x REAL, y REAL
);
"""


class SegmentStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def new_run(self, config: dict[str, Any], cluster_method: str, best_k: int,
                projection: str) -> int:
        cur = self.conn.execute(
            "INSERT INTO runs(created_at, config, cluster_method, best_k, projection) "
            "VALUES(?,?,?,?,?)",
            (datetime.now(timezone.utc).isoformat(), json.dumps(config, default=str),
             cluster_method, best_k, projection),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def save_segments(self, run_id: int, profile: pd.DataFrame, personas: dict[int, str]) -> None:
        for _, r in profile.iterrows():
            self.conn.execute(
                "INSERT INTO segments(run_id, segment, name, n_customers, recency_days, "
                "frequency, monetary, predicted_clv, persona) VALUES(?,?,?,?,?,?,?,?,?)",
                (run_id, int(r["segment"]), r["name"], int(r["n_customers"]),
                 float(r["recency_days"]), float(r["frequency"]), float(r["monetary"]),
                 float(r.get("predicted_clv", float("nan"))), personas.get(int(r["segment"]), "")),
            )
        self.conn.commit()

    def save_customers(self, run_id: int, df: pd.DataFrame) -> None:
        rows = [
            (run_id, str(r["customer_id"]), int(r["segment"]), r.get("rfm_tier", ""),
             float(r["recency_days"]), int(r["n_transactions"]), float(r["total_amount"]),
             float(r.get("predicted_clv", float("nan"))), float(r["x"]), float(r["y"]))
            for _, r in df.iterrows()
        ]
        self.conn.executemany(
            "INSERT INTO customers(run_id, customer_id, segment, rfm_tier, recency_days, "
            "frequency, monetary, predicted_clv, x, y) VALUES(?,?,?,?,?,?,?,?,?,?)",
            rows,
        )
        self.conn.commit()

    def latest_run(self) -> int | None:
        row = self.conn.execute("SELECT MAX(run_id) AS r FROM runs").fetchone()
        return int(row["r"]) if row and row["r"] is not None else None

    def get_segments(self, run_id: int) -> list[dict[str, Any]]:
        cur = self.conn.execute("SELECT * FROM segments WHERE run_id=? ORDER BY segment", (run_id,))
        return [dict(r) for r in cur.fetchall()]

    def get_customers(self, run_id: int, limit: int | None = None) -> list[dict[str, Any]]:
        q = "SELECT * FROM customers WHERE run_id=?"
        if limit:
            q += f" LIMIT {int(limit)}"
        cur = self.conn.execute(q, (run_id,))
        return [dict(r) for r in cur.fetchall()]

    def get_customer(self, run_id: int, customer_id: str) -> dict[str, Any] | None:
        cur = self.conn.execute(
            "SELECT * FROM customers WHERE run_id=? AND customer_id=?", (run_id, customer_id)
        )
        row = cur.fetchone()
        return dict(row) if row else None
