"""Auto-profile and name each segment from its centroid statistics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def profile_segments(rfm: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Aggregate RFM/CLV stats per cluster and derive a human-readable name."""
    df = rfm.copy()
    df["segment"] = labels

    agg = df.groupby("segment").agg(
        n_customers=("recency_days", "size"),
        recency_days=("recency_days", "median"),
        frequency=("n_transactions", "median"),
        monetary=("total_amount", "median"),
        avg_amount=("avg_amount", "median"),
    )
    if "predicted_clv" in df.columns:
        agg["predicted_clv"] = df.groupby("segment")["predicted_clv"].median()

    # rank segments on each axis (relative to the population) to name them
    r_rank = agg["recency_days"].rank(ascending=True)   # smaller recency = better
    f_rank = agg["frequency"].rank(ascending=False)
    m_rank = agg["monetary"].rank(ascending=False)
    n = len(agg)
    names = []
    for seg in agg.index:
        names.append(_name_segment(r_rank[seg], f_rank[seg], m_rank[seg], n))
    agg["name"] = names
    return agg.reset_index()


def _name_segment(r_rank: float, f_rank: float, m_rank: float, n: int) -> str:
    """r_rank low = recent; f_rank/m_rank low = high frequency/spend."""
    value = (f_rank + m_rank) / 2.0
    recent = r_rank <= n / 2.0
    high_value = value <= n / 2.0
    if recent and high_value:
        return "High-Value Active"
    if recent and not high_value:
        return "New / Low-Value"
    if not recent and high_value:
        return "At-Risk High-Value"
    return "Lapsed / Low-Value"
