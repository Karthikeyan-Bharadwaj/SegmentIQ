"""Generative simulators for the BG/NBD and Gamma-Gamma models.

These power both the synthetic transaction log and the parameter-recovery tests:
we simulate from known parameters, fit, and check the estimates come back.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def simulate_bgnbd(
    n_customers: int,
    T: float | np.ndarray,
    r: float,
    alpha: float,
    a: float,
    b: float,
    seed: int = 42,
) -> pd.DataFrame:
    """Simulate calibration summaries (frequency, recency, T) from BG/NBD.

    lambda ~ Gamma(r, scale=1/alpha); p ~ Beta(a, b). After the first purchase at
    time 0, inter-purchase times are Exponential(lambda); after each purchase the
    customer drops out with probability p.
    """
    rng = np.random.default_rng(seed)
    T_arr = np.full(n_customers, T, dtype=float) if np.isscalar(T) else np.asarray(T, float)

    lam = rng.gamma(shape=r, scale=1.0 / alpha, size=n_customers)
    p = rng.beta(a, b, size=n_customers)

    freq = np.zeros(n_customers, dtype=int)
    rec = np.zeros(n_customers, dtype=float)
    for i in range(n_customers):
        t = 0.0
        last = 0.0
        count = 0
        while True:
            # drop out after the current purchase?
            if rng.random() < p[i]:
                break
            dt = rng.exponential(1.0 / lam[i])
            t += dt
            if t > T_arr[i]:
                break
            count += 1
            last = t
        freq[i] = count
        rec[i] = last
    return pd.DataFrame({"frequency": freq, "recency": rec, "T": T_arr})


def simulate_bgnbd_events(
    n_customers: int,
    T_total: float,
    r: float,
    alpha: float,
    a: float,
    b: float,
    seed: int = 42,
) -> list[np.ndarray]:
    """Simulate full repeat-purchase event times in (0, T_total] per customer.

    Returns a list of arrays of repeat-purchase times (the implicit first purchase
    at time 0 is excluded). Splitting a single trajectory at a cutoff yields aligned
    calibration and holdout data for the *same* customer.
    """
    rng = np.random.default_rng(seed)
    lam = rng.gamma(shape=r, scale=1.0 / alpha, size=n_customers)
    p = rng.beta(a, b, size=n_customers)

    events: list[np.ndarray] = []
    for i in range(n_customers):
        t = 0.0
        times: list[float] = []
        while True:
            if rng.random() < p[i]:
                break
            t += rng.exponential(1.0 / lam[i])
            if t > T_total:
                break
            times.append(t)
        events.append(np.asarray(times, dtype=float))
    return events


def simulate_gamma_gamma(
    frequency: np.ndarray,
    p: float,
    q: float,
    gamma: float,
    seed: int = 42,
) -> np.ndarray:
    """Simulate observed mean spend ``m`` for customers with given frequencies.

    nu ~ Gamma(q, scale=1/gamma); each transaction value ~ Gamma(p, scale=1/nu);
    m is the per-customer mean over ``frequency`` transactions (>=1 used).
    """
    rng = np.random.default_rng(seed)
    freq = np.asarray(frequency, dtype=int)
    n = len(freq)
    nu = rng.gamma(shape=q, scale=1.0 / gamma, size=n)
    m = np.zeros(n, dtype=float)
    for i in range(n):
        k = max(1, freq[i])
        vals = rng.gamma(shape=p, scale=1.0 / nu[i], size=k)
        m[i] = float(np.mean(vals))
    return m
