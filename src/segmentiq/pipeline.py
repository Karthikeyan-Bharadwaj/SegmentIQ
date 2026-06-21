"""End-to-end orchestration:

  transactions -> RFM -> clustering + RFM tiers -> CLV (BG/NBD + Gamma-Gamma)
  -> 2D projection -> segment profiles -> personas -> SQLite.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .clv.fit import fit_clv, predict_clv
from .config import AppConfig
from .data.ingest import load_transactions
from .logging_setup import get_logger
from .persona import generate_personas
from .projection import project_2d
from .rfm import compute_rfm, rfm_scores, scale_features
from .segment.cluster import select_clusters
from .segment.profile import profile_segments
from .store import SegmentStore

log = get_logger(__name__)


@dataclass
class PipelineResult:
    run_id: int
    rfm: pd.DataFrame
    profile: pd.DataFrame
    personas: dict[int, str]
    cluster_method: str
    best_k: int
    projection: str
    holdout: dict[str, float] = field(default_factory=dict)


def run_pipeline(cfg: AppConfig, store: SegmentStore | None = None) -> PipelineResult:
    own = store is None
    if store is None:
        store = SegmentStore(cfg.store.db_path)

    tx = load_transactions(cfg)
    log.info("loaded %d transactions, %d customers", len(tx), tx["customer_id"].nunique())

    # calibration/holdout split for CLV validation
    split_date = _split_date(tx, cfg.data.observation_split)
    cal = tx[tx["invoice_date"] <= split_date]
    hold = tx[tx["invoice_date"] > split_date]

    rfm = compute_rfm(tx)
    rfm = rfm_scores(rfm)

    # CLV fitted on calibration window, validated on holdout
    cal_rfm = compute_rfm(cal, observation_end=split_date)
    clv_model = fit_clv(cal_rfm, penalizer=cfg.clv.penalizer, seed=cfg.seed)
    holdout_metrics = _holdout_calibration(clv_model, cal_rfm, hold, split_date, tx)

    clv_pred = predict_clv(
        clv_model, rfm, horizon_days=cfg.clv.horizon_days,
        discount_rate_annual=cfg.clv.discount_rate_annual,
    )
    rfm["predicted_clv"] = clv_pred["predicted_clv"].to_numpy()
    rfm["expected_txns_horizon"] = clv_pred["expected_txns_horizon"].to_numpy()

    # clustering
    X = scale_features(rfm, scaling=cfg.rfm.scaling)
    cluster = select_clusters(
        X, method=cfg.cluster.method, k_min=cfg.cluster.k_min,
        k_max=cfg.cluster.k_max, random_state=cfg.cluster.random_state,
    )
    rfm["segment"] = cluster.labels

    coords, proj_method = project_2d(X, method=cfg.projection.method, seed=cfg.seed)
    rfm["x"] = coords[:, 0]
    rfm["y"] = coords[:, 1]

    profile = profile_segments(rfm, cluster.labels)
    personas = generate_personas(profile, cfg.persona)

    run_id = store.new_run(cfg.model_dump(), cluster.method, cluster.best_k, proj_method)
    store.save_segments(run_id, profile, personas)
    cust = rfm.reset_index()
    store.save_customers(run_id, cust)
    log.info("run %d: method=%s k=%d proj=%s", run_id, cluster.method, cluster.best_k, proj_method)

    if own:
        store.close()
    return PipelineResult(
        run_id=run_id, rfm=rfm, profile=profile, personas=personas,
        cluster_method=cluster.method, best_k=cluster.best_k,
        projection=proj_method, holdout=holdout_metrics,
    )


def _split_date(tx: pd.DataFrame, frac: float) -> pd.Timestamp:
    lo = tx["invoice_date"].min()
    hi = tx["invoice_date"].max()
    return lo + (hi - lo) * frac


def _holdout_calibration(clv_model, cal_rfm, hold, split_date, tx) -> dict[str, float]:
    """Predicted vs actual repeat purchases in the holdout window."""
    from .clv.bgnbd import conditional_expected_transactions

    horizon = float((tx["invoice_date"].max() - split_date).days)
    if horizon <= 0:
        return {}
    pred = conditional_expected_transactions(
        clv_model.bgnbd, horizon,
        cal_rfm["frequency"].to_numpy(), cal_rfm["recency"].to_numpy(),
        cal_rfm["T"].to_numpy(),
    )
    actual_counts = hold.groupby("customer_id")["invoice_date"].count()
    actual = cal_rfm.index.to_series().map(actual_counts).fillna(0.0).to_numpy()
    pred = np.asarray(pred, dtype=float)
    mask = np.isfinite(pred)
    pred, actual = pred[mask], actual[mask]
    corr = float(np.corrcoef(pred, actual)[0, 1]) if len(pred) > 2 and pred.std() > 0 else 0.0
    mae = float(np.mean(np.abs(pred - actual)))
    return {
        "horizon_days": horizon,
        "pred_total": float(pred.sum()),
        "actual_total": float(actual.sum()),
        "correlation": corr,
        "mae": mae,
    }
