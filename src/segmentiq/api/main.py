"""FastAPI app serving segments, the projection scatter, and per-customer lookup.

Reads from the latest SQLite run produced by ``segmentiq run``. If no run exists,
it executes the pipeline once on startup so the API is usable out of the box.
"""

from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from ..config import AppConfig, load_config
from ..paths import DEFAULT_CONFIG
from ..pipeline import run_pipeline
from ..store import SegmentStore

app = FastAPI(title="SegmentIQ", version="0.1.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    try:
        return load_config(DEFAULT_CONFIG)
    except FileNotFoundError:
        return AppConfig()


@lru_cache(maxsize=1)
def get_store() -> SegmentStore:
    cfg = get_config()
    store = SegmentStore(cfg.store.db_path)
    if store.latest_run() is None:
        run_pipeline(cfg, store=store)
    return store


def _run_id() -> int:
    rid = get_store().latest_run()
    if rid is None:
        raise HTTPException(status_code=404, detail="no runs available")
    return rid


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/segments")
def segments() -> dict:
    store = get_store()
    rid = _run_id()
    return {"run_id": rid, "segments": store.get_segments(rid)}


@app.get("/scatter")
def scatter(limit: int = 3000) -> dict:
    store = get_store()
    rid = _run_id()
    rows = store.get_customers(rid, limit=limit)
    return {
        "run_id": rid,
        "points": [
            {"x": r["x"], "y": r["y"], "segment": r["segment"],
             "clv": r["predicted_clv"], "customer_id": r["customer_id"]}
            for r in rows
        ],
    }


@app.get("/customer/{customer_id}")
def customer(customer_id: str) -> dict:
    store = get_store()
    rid = _run_id()
    row = store.get_customer(rid, customer_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"unknown customer {customer_id}")
    return row
