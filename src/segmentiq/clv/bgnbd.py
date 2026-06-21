"""BG/NBD purchase-frequency model, likelihood implemented from scratch.

Reference: Fader, Hardie & Lee (2005), "Counting Your Customers the Easy Way:
An Alternative to the Pareto/NBD Model".

Per-customer calibration data:
  x   = number of *repeat* transactions in (0, T]
  t_x = recency: time of the last repeat transaction (0 if x == 0)
  T   = total observation length since the first transaction

Latent model:
  transaction rate      lambda ~ Gamma(r, alpha)        (rate parameterisation)
  dropout probability   p      ~ Beta(a, b)

The individual likelihood factorises (with B the Beta function) as

  L = [Gamma(r+x)/Gamma(r) * alpha^r]
      * { B(a, b+x)/B(a, b) * (alpha+T)^-(r+x)
          + 1[x>0] * B(a+1, b+x-1)/B(a, b) * (alpha+t_x)^-(r+x) }

which we evaluate in log-space with a stable log-sum-exp.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, hyp2f1, logsumexp


@dataclass
class BGNBDParams:
    r: float
    alpha: float
    a: float
    b: float

    def as_tuple(self) -> tuple[float, float, float, float]:
        return self.r, self.alpha, self.a, self.b


def _ll_terms(params, x, t_x, T):
    r, alpha, a, b = params
    x = np.asarray(x, dtype=float)
    t_x = np.asarray(t_x, dtype=float)
    T = np.asarray(T, dtype=float)

    a1 = gammaln(r + x) - gammaln(r) + r * np.log(alpha)
    a2 = gammaln(a + b) + gammaln(b + x) - gammaln(b) - gammaln(a + b + x)
    a3 = -(r + x) * np.log(alpha + T)
    # second mixture term only contributes when x > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        a4 = np.log(a) - np.log(b + x - 1) - (r + x) * np.log(alpha + t_x)
    a4 = np.where(x > 0, a4, -np.inf)

    stacked = np.stack([a3, a4], axis=0)
    log_mix = logsumexp(stacked, axis=0)
    return a1 + a2 + log_mix


def bgnbd_negative_log_likelihood(
    log_params: np.ndarray, x, t_x, T, penalizer: float = 0.0
) -> float:
    """Negative log-likelihood as a function of *log* params (keeps them positive)."""
    params = np.exp(np.asarray(log_params, dtype=float))
    ll = _ll_terms(params, x, t_x, T)
    nll = -float(np.sum(ll))
    if penalizer:
        nll += penalizer * float(np.sum(params ** 2))
    return nll


def fit_bgnbd(x, t_x, T, penalizer: float = 0.0, seed: int = 42) -> BGNBDParams:
    """MLE via L-BFGS-B on log-params with a few random restarts."""
    x = np.asarray(x, dtype=float)
    t_x = np.asarray(t_x, dtype=float)
    T = np.asarray(T, dtype=float)

    rng = np.random.default_rng(seed)
    inits = [np.array([1.0, 1.0, 1.0, 1.0])]
    for _ in range(4):
        inits.append(rng.uniform(0.1, 3.0, size=4))

    best = None
    for init in inits:
        res = minimize(
            bgnbd_negative_log_likelihood,
            np.log(init),
            args=(x, t_x, T, penalizer),
            method="L-BFGS-B",
        )
        if best is None or res.fun < best.fun:
            best = res
    r, alpha, a, b = np.exp(best.x)
    return BGNBDParams(r=float(r), alpha=float(alpha), a=float(a), b=float(b))


def expected_transactions(params: BGNBDParams, t: float | np.ndarray) -> np.ndarray:
    """Unconditional E[X(t)]: expected number of transactions by time ``t``."""
    r, alpha, a, b = params.as_tuple()
    t = np.asarray(t, dtype=float)
    first = (a + b - 1.0) / (a - 1.0)
    hyp = hyp2f1(r, b, a + b - 1.0, t / (alpha + t))
    return first * (1.0 - (alpha / (alpha + t)) ** r * hyp)


def conditional_expected_transactions(
    params: BGNBDParams, t: float, x, t_x, T
) -> np.ndarray:
    """E[Y(t) | x, t_x, T]: expected transactions in the next ``t`` for each customer."""
    r, alpha, a, b = params.as_tuple()
    x = np.asarray(x, dtype=float)
    t_x = np.asarray(t_x, dtype=float)
    T = np.asarray(T, dtype=float)

    hyp = hyp2f1(r + x, b + x, a + b + x - 1.0, t / (alpha + T + t))
    numer = (a + b + x - 1.0) / (a - 1.0)
    numer = numer * (1.0 - ((alpha + T) / (alpha + T + t)) ** (r + x) * hyp)

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = (a / (b + x - 1.0)) * ((alpha + T) / (alpha + t_x)) ** (r + x)
    ratio = np.where(x > 0, ratio, 0.0)
    denom = 1.0 + ratio
    return numer / denom
