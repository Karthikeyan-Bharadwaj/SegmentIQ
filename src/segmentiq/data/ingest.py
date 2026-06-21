"""Load a transaction log from CSV or fall back to synthetic data."""

from __future__ import annotations

import pandas as pd

from ..config import AppConfig
from ..logging_setup import get_logger
from .synthetic import make_synthetic_transactions

log = get_logger(__name__)


def load_transactions(cfg: AppConfig) -> pd.DataFrame:
    d = cfg.data
    if d.csv_path is None:
        log.info("No csv_path set; generating synthetic transactions.")
        return make_synthetic_transactions(d.synthetic_customers, d.synthetic_days, cfg.seed)

    raw = pd.read_csv(d.csv_path)
    df = raw.rename(
        columns={
            d.customer_column: "customer_id",
            d.date_column: "invoice_date",
            d.amount_column: "amount",
        }
    )[["customer_id", "invoice_date", "amount"]]
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    df = df[df["amount"] > 0]
    return df.sort_values(["customer_id", "invoice_date"]).reset_index(drop=True)
