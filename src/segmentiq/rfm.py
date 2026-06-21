"""RFM feature engineering and classic rule-based RFM tiers.

Two related views of the same transaction log:

* **BTYD calibration summary** (for BG/NBD + Gamma-Gamma): per customer
  ``frequency`` (repeat purchases), ``recency`` = t_x (age at last purchase),
  ``T`` (age at observation end), ``monetary`` (mean value of repeat purchases).
* **Classic RFM scores**: recency in days-since-last-purchase, total frequency,
  average monetary value, each scored into quintiles, plus interpretable tiers.

Time is measured in days. ``observation_end`` defaults to the last invoice date.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler


def compute_rfm(
    transactions: pd.DataFrame, observation_end: pd.Timestamp | None = None
) -> pd.DataFrame:
    tx = transactions.copy()
    tx["invoice_date"] = pd.to_datetime(tx["invoice_date"])
    if observation_end is None:
        observation_end = tx["invoice_date"].max()

    grp = tx.groupby("customer_id")
    first = grp["invoice_date"].min()
    last = grp["invoice_date"].max()
    n_tx = grp["invoice_date"].count()
    total_amount = grp["amount"].sum()

    frequency = (n_tx - 1).clip(lower=0)
    recency = (last - first).dt.days.astype(float)      # t_x
    T = (observation_end - first).dt.days.astype(float)
    recency_days = (observation_end - last).dt.days.astype(float)

    # monetary for BTYD: mean value of *repeat* purchases (exclude the first)
    repeat_amount = (total_amount - grp["amount"].first())
    monetary = np.where(frequency > 0, repeat_amount / frequency.replace(0, np.nan), 0.0)
    monetary = np.nan_to_num(monetary, nan=0.0)

    out = pd.DataFrame(
        {
            "frequency": frequency.astype(float),
            "recency": recency,
            "T": T.clip(lower=0.0),
            "monetary": monetary,
            "recency_days": recency_days,
            "n_transactions": n_tx.astype(int),
            "total_amount": total_amount.astype(float),
            "avg_amount": (total_amount / n_tx).astype(float),
        }
    )
    out.index.name = "customer_id"
    return out


def _quintile_score(series: pd.Series, ascending: bool) -> pd.Series:
    """Map to integer scores 1..5 by quantile; ``ascending`` controls direction."""
    ranks = series.rank(method="first", ascending=ascending)
    try:
        return pd.qcut(ranks, 5, labels=[1, 2, 3, 4, 5]).astype(int)
    except ValueError:  # too few distinct values
        bins = pd.cut(ranks, 5, labels=[1, 2, 3, 4, 5])
        return bins.astype("Int64").fillna(3).astype(int)


def rfm_scores(rfm: pd.DataFrame) -> pd.DataFrame:
    df = rfm.copy()
    # recency: fewer days since last purchase => higher score
    df["R"] = _quintile_score(df["recency_days"], ascending=False)
    df["F"] = _quintile_score(df["n_transactions"], ascending=True)
    df["M"] = _quintile_score(df["total_amount"], ascending=True)
    df["rfm_tier"] = [
        _tier(r, f, m) for r, f, m in zip(df["R"], df["F"], df["M"])
    ]
    return df


def _tier(r: int, f: int, m: int) -> str:
    fm = (f + m) / 2.0
    if r >= 4 and fm >= 4:
        return "Champions"
    if r >= 3 and fm >= 3:
        return "Loyal"
    if r >= 4 and fm < 3:
        return "Promising"
    if r <= 2 and fm >= 3:
        return "At Risk"
    if r <= 2 and fm <= 2:
        return "Hibernating"
    return "Needs Attention"


def scale_features(rfm: pd.DataFrame, scaling: str = "robust") -> np.ndarray:
    """Scale the clustering features (log1p of R/F/M magnitudes)."""
    feats = np.column_stack(
        [
            np.log1p(rfm["recency_days"].to_numpy()),
            np.log1p(rfm["n_transactions"].to_numpy()),
            np.log1p(rfm["total_amount"].to_numpy()),
        ]
    )
    scaler = RobustScaler() if scaling == "robust" else StandardScaler()
    return scaler.fit_transform(feats)
