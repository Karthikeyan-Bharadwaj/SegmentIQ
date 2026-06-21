"""RFM math on a hand-built transaction log."""

import pandas as pd

from segmentiq.rfm import compute_rfm, rfm_scores


def _toy():
    # one customer, 3 purchases over 30 days; observation end day 40
    return pd.DataFrame(
        {
            "customer_id": ["A", "A", "A", "B"],
            "invoice_date": pd.to_datetime(
                ["2023-01-01", "2023-01-11", "2023-01-31", "2023-01-01"]
            ),
            "amount": [100.0, 50.0, 30.0, 200.0],
        }
    )


def test_btyd_summary_values():
    obs_end = pd.Timestamp("2023-02-10")
    rfm = compute_rfm(_toy(), observation_end=obs_end)
    a = rfm.loc["A"]
    # frequency = 3 purchases - 1 = 2 repeat purchases
    assert a["frequency"] == 2
    # recency t_x = last - first = Jan31 - Jan1 = 30 days
    assert a["recency"] == 30
    # T = obs_end - first = Feb10 - Jan1 = 40 days
    assert a["T"] == 40
    # monetary = mean of repeat purchases = (50 + 30) / 2 = 40
    assert abs(a["monetary"] - 40.0) < 1e-9
    # days since last purchase = Feb10 - Jan31 = 10
    assert a["recency_days"] == 10


def test_single_purchase_customer_has_zero_frequency():
    obs_end = pd.Timestamp("2023-02-10")
    rfm = compute_rfm(_toy(), observation_end=obs_end)
    b = rfm.loc["B"]
    assert b["frequency"] == 0
    assert b["monetary"] == 0.0
    assert b["recency"] == 0


def test_rfm_scores_in_range():
    obs_end = pd.Timestamp("2023-02-10")
    scored = rfm_scores(compute_rfm(_toy(), observation_end=obs_end))
    for col in ("R", "F", "M"):
        assert scored[col].between(1, 5).all()
    assert "rfm_tier" in scored.columns
