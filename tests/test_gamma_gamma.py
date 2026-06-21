"""Gamma-Gamma: shrinkage sanity + parameter recovery from simulation."""

import numpy as np

from segmentiq.clv.gamma_gamma import (
    GammaGammaParams,
    conditional_expected_average_profit,
    fit_gamma_gamma,
    population_mean,
)
from segmentiq.clv.simulate import simulate_gamma_gamma


def test_shrinkage_between_individual_and_population():
    params = GammaGammaParams(p=1.0, q=6.0, gamma=250.0)  # population mean 50
    pop = population_mean(params)
    # low-frequency customer is shrunk strongly toward population mean
    low = conditional_expected_average_profit(params, np.array([1.0]), np.array([100.0]))[0]
    # high-frequency customer stays close to its own observed mean
    high = conditional_expected_average_profit(params, np.array([50.0]), np.array([100.0]))[0]
    assert abs(low - pop) < abs(low - 100.0)
    assert abs(high - 100.0) < abs(high - pop)


def test_population_mean_formula():
    params = GammaGammaParams(p=2.0, q=3.0, gamma=15.0)
    assert abs(population_mean(params) - (2.0 * 15.0 / (3.0 - 1.0))) < 1e-9


def test_parameter_recovery():
    true_p, true_q, true_gamma = 5.0, 3.0, 8.0
    rng = np.random.default_rng(0)
    freq = rng.integers(2, 15, size=8000)
    m = simulate_gamma_gamma(freq, true_p, true_q, true_gamma, seed=3)
    est = fit_gamma_gamma(freq, m, seed=1)

    true_pop = true_p * true_gamma / (true_q - 1.0)
    est_pop = population_mean(est)
    # population mean is the well-identified quantity; recover it tightly
    assert abs(est_pop - true_pop) / true_pop < 0.10
