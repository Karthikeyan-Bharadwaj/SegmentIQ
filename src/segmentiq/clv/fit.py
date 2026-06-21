"""Combine BG/NBD + Gamma-Gamma into discounted customer lifetime value.

CLV over a horizon is the sum of monthly expected transactions (from BG/NBD)
times the customer's expected average profit (from Gamma-Gamma), discounted at a
monthly rate derived from the configured annual discount rate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .bgnbd import BGNBDParams, conditional_expected_transactions, fit_bgnbd
from .gamma_gamma import (
    GammaGammaParams,
    conditional_expected_average_profit,
    fit_gamma_gamma,
)


@dataclass
class CLVModel:
    bgnbd: BGNBDParams
    gamma_gamma: GammaGammaParams


def fit_clv(rfm: pd.DataFrame, penalizer: float = 0.0, seed: int = 42) -> CLVModel:
    """Fit both sub-models. ``rfm`` needs columns frequency, recency, T, monetary."""
    bg = fit_bgnbd(
        rfm["frequency"].to_numpy(),
        rfm["recency"].to_numpy(),
        rfm["T"].to_numpy(),
        penalizer=penalizer,
        seed=seed,
    )
    gg = fit_gamma_gamma(
        rfm["frequency"].to_numpy(),
        rfm["monetary"].to_numpy(),
        penalizer=penalizer,
        seed=seed,
    )
    return CLVModel(bgnbd=bg, gamma_gamma=gg)


def predict_clv(
    model: CLVModel,
    rfm: pd.DataFrame,
    horizon_days: int = 180,
    discount_rate_annual: float = 0.10,
    freq_days: int = 30,
) -> pd.DataFrame:
    """Per-customer expected future transactions, avg profit and discounted CLV."""
    x = rfm["frequency"].to_numpy()
    t_x = rfm["recency"].to_numpy()
    T = rfm["T"].to_numpy()
    m = rfm["monetary"].to_numpy()

    avg_profit = conditional_expected_average_profit(model.gamma_gamma, x, m)

    n_periods = max(1, int(round(horizon_days / freq_days)))
    monthly_discount = (1.0 + discount_rate_annual) ** (freq_days / 365.0) - 1.0

    clv = np.zeros(len(rfm), dtype=float)
    prev = np.zeros(len(rfm), dtype=float)
    expected_horizon_txns = conditional_expected_transactions(
        model.bgnbd, horizon_days, x, t_x, T
    )
    for i in range(1, n_periods + 1):
        cum = conditional_expected_transactions(model.bgnbd, freq_days * i, x, t_x, T)
        period_txns = cum - prev
        prev = cum
        discount = (1.0 + monthly_discount) ** i
        clv += (period_txns * avg_profit) / discount

    return pd.DataFrame(
        {
            "customer_id": rfm.index if rfm.index.name else rfm.get("customer_id", rfm.index),
            "expected_txns_horizon": expected_horizon_txns,
            "expected_avg_profit": avg_profit,
            "predicted_clv": clv,
        }
    ).reset_index(drop=True)
