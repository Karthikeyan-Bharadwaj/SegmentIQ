"""Gamma-Gamma monetary-value model, likelihood implemented from scratch.

Reference: Fader & Hardie (2013), "The Gamma-Gamma Model of Monetary Value".

Each transaction value z ~ Gamma(shape=p, rate=nu); the customer-level rate
nu ~ Gamma(shape=q, rate=gamma). For a customer with ``x`` transactions and
observed mean spend ``m``, the sum S = x*m ~ Gamma(p*x, nu). Marginalising nu
and changing variables to the *average* m gives the per-customer log density

  ln f(m) = lnGamma(px+q) - lnGamma(px) - lnGamma(q)
            + q*ln(gamma) + (px-1)*ln(m) + px*ln(x) - (px+q)*ln(x*m + gamma)

Fit on repeat customers with x > 0 and m > 0. The model assumes monetary value
is independent of purchase frequency (checked in practice via low correlation).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln


@dataclass
class GammaGammaParams:
    p: float
    q: float
    gamma: float

    def as_tuple(self) -> tuple[float, float, float]:
        return self.p, self.q, self.gamma


def _ll_terms(params, x, m):
    p, q, v = params
    x = np.asarray(x, dtype=float)
    m = np.asarray(m, dtype=float)
    return (
        gammaln(p * x + q)
        - gammaln(p * x)
        - gammaln(q)
        + q * np.log(v)
        + (p * x - 1.0) * np.log(m)
        + (p * x) * np.log(x)
        - (p * x + q) * np.log(x * m + v)
    )


def gamma_gamma_negative_log_likelihood(
    log_params: np.ndarray, x, m, penalizer: float = 0.0
) -> float:
    params = np.exp(np.asarray(log_params, dtype=float))
    ll = _ll_terms(params, x, m)
    nll = -float(np.sum(ll))
    if penalizer:
        nll += penalizer * float(np.sum(params ** 2))
    return nll


def fit_gamma_gamma(x, m, penalizer: float = 0.0, seed: int = 42) -> GammaGammaParams:
    x = np.asarray(x, dtype=float)
    m = np.asarray(m, dtype=float)
    mask = (x > 0) & (m > 0)
    x, m = x[mask], m[mask]

    rng = np.random.default_rng(seed)
    inits = [np.array([1.0, 1.0, 1.0])]
    for _ in range(4):
        inits.append(rng.uniform(0.5, 4.0, size=3))

    best = None
    for init in inits:
        res = minimize(
            gamma_gamma_negative_log_likelihood,
            np.log(init),
            args=(x, m, penalizer),
            method="L-BFGS-B",
        )
        if best is None or res.fun < best.fun:
            best = res
    p, q, g = np.exp(best.x)
    return GammaGammaParams(p=float(p), q=float(q), gamma=float(g))


def population_mean(params: GammaGammaParams) -> float:
    """E[M] across the population = p*gamma/(q-1) (requires q > 1)."""
    p, q, v = params.as_tuple()
    return float(p * v / (q - 1.0))


def conditional_expected_average_profit(params: GammaGammaParams, x, m) -> np.ndarray:
    """Bayesian shrinkage estimate of a customer's true average transaction value."""
    p, q, v = params.as_tuple()
    x = np.asarray(x, dtype=float)
    m = np.asarray(m, dtype=float)
    individual_weight = (p * x) / (p * x + q - 1.0)
    pop_mean = p * v / (q - 1.0)
    return (1.0 - individual_weight) * pop_mean + individual_weight * m
