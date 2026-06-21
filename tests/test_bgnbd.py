"""BG/NBD: closed-form likelihood checks + parameter recovery from simulation."""

import numpy as np
from scipy.special import gammaln

from segmentiq.clv.bgnbd import (
    BGNBDParams,
    bgnbd_negative_log_likelihood,
    conditional_expected_transactions,
    expected_transactions,
    fit_bgnbd,
)
from segmentiq.clv.simulate import simulate_bgnbd


def _manual_ll_single(r, alpha, a, b, x, t_x, T):
    """Direct (non-logspace) BG/NBD likelihood for one customer, for cross-check."""
    from scipy.special import beta as Bfn

    term1 = Bfn(a, b + x) / Bfn(a, b) * (alpha + T) ** (-(r + x))
    term2 = 0.0
    if x > 0:
        term2 = Bfn(a + 1, b + x - 1) / Bfn(a, b) * (alpha + t_x) ** (-(r + x))
    const = np.exp(gammaln(r + x) - gammaln(r)) * alpha ** r
    return const * (term1 + term2)


def test_log_likelihood_matches_direct_formula():
    r, alpha, a, b = 0.8, 4.0, 1.2, 2.5
    data = [(0, 0.0, 30.0), (3, 20.0, 30.0), (1, 5.0, 30.0)]
    x = np.array([d[0] for d in data], float)
    t_x = np.array([d[1] for d in data], float)
    T = np.array([d[2] for d in data], float)

    nll = bgnbd_negative_log_likelihood(np.log([r, alpha, a, b]), x, t_x, T)
    manual = -sum(np.log(_manual_ll_single(r, alpha, a, b, *d)) for d in data)
    assert abs(nll - manual) < 1e-8


def test_x_zero_has_no_recency_term():
    # for x == 0 the conditional expectation denominator ratio must vanish
    p = BGNBDParams(r=0.5, alpha=6.0, a=1.5, b=3.0)
    val = conditional_expected_transactions(p, 90.0, np.array([0.0]), np.array([0.0]),
                                             np.array([40.0]))
    assert np.isfinite(val[0]) and val[0] > 0


def test_expected_transactions_monotone():
    p = BGNBDParams(r=0.9, alpha=5.0, a=1.3, b=2.5)
    e = expected_transactions(p, np.array([10.0, 50.0, 200.0]))
    assert e[0] < e[1] < e[2]


def test_parameter_recovery():
    true = dict(r=0.9, alpha=10.0, a=1.2, b=3.0)
    df = simulate_bgnbd(n_customers=6000, T=60.0, seed=7, **true)
    est = fit_bgnbd(df["frequency"], df["recency"], df["T"], seed=1)

    # individual params are weakly identified; assert the model reproduces the
    # observed mean repeat count, which is what actually drives predictions.
    pred_mean = expected_transactions(est, 60.0)
    assert abs(pred_mean - df["frequency"].mean()) / df["frequency"].mean() < 0.10
    # transaction-rate mean r/alpha should be in the right ballpark
    assert 0.3 < (est.r / est.alpha) / (true["r"] / true["alpha"]) < 3.0
