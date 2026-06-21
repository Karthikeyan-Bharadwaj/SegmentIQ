"""Online-Retail-style synthetic transaction log (zero network).

Customers are simulated from a BG/NBD purchase process with Gamma-Gamma spend, so
the downstream CLV models have real structure to recover. Output is a tidy
transaction log: customer_id, invoice_date, amount.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# "ground truth" parameters baked into the synthetic world
TRUE_BGNBD = dict(r=0.9, alpha=12.0, a=1.2, b=2.8)
TRUE_GAMMA_GAMMA = dict(p=3.5, q=4.0, gamma=40.0)


def make_synthetic_transactions(
    n_customers: int = 2000, days: int = 365, seed: int = 42
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2023-01-01")

    lam = rng.gamma(shape=TRUE_BGNBD["r"], scale=1.0 / TRUE_BGNBD["alpha"], size=n_customers)
    p_drop = rng.beta(TRUE_BGNBD["a"], TRUE_BGNBD["b"], size=n_customers)
    nu = rng.gamma(shape=TRUE_GAMMA_GAMMA["q"], scale=1.0 / TRUE_GAMMA_GAMMA["gamma"],
                   size=n_customers)

    rows = []
    for c in range(n_customers):
        cid = f"C{c:05d}"
        # staggered first-purchase so observation windows T differ across customers
        t0 = rng.uniform(0, days * 0.4)
        t = t0
        # first purchase always happens
        amt = rng.gamma(shape=TRUE_GAMMA_GAMMA["p"], scale=1.0 / nu[c])
        rows.append((cid, start + pd.Timedelta(days=float(t)), round(float(amt), 2)))
        while True:
            if rng.random() < p_drop[c]:
                break
            t += rng.exponential(1.0 / lam[c])
            if t > days:
                break
            amt = rng.gamma(shape=TRUE_GAMMA_GAMMA["p"], scale=1.0 / nu[c])
            rows.append((cid, start + pd.Timedelta(days=float(t)), round(float(amt), 2)))

    df = pd.DataFrame(rows, columns=["customer_id", "invoice_date", "amount"])
    return df.sort_values(["customer_id", "invoice_date"]).reset_index(drop=True)
