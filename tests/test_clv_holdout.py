"""End-to-end CLV calibration: predicted future purchases track actuals.

We simulate one full event trajectory per customer, split it at a cutoff into a
calibration summary and a holdout window, fit BG/NBD on calibration, and check the
conditional expected transactions match the holdout actuals (the standard
"predicted vs actual" calibration check from the BTYD literature).
"""

import numpy as np

from segmentiq.clv.bgnbd import conditional_expected_transactions, fit_bgnbd
from segmentiq.clv.simulate import simulate_bgnbd_events


def _summary(events, cutoff):
    freq, rec, T = [], [], []
    for ev in events:
        cal = ev[ev <= cutoff]
        freq.append(len(cal))
        rec.append(cal[-1] if len(cal) else 0.0)
        T.append(cutoff)
    return np.array(freq, float), np.array(rec, float), np.array(T, float)


def test_predicted_vs_actual_holdout_correlates():
    true = dict(r=0.8, alpha=8.0, a=1.3, b=2.5)
    cal_T, hold_t = 90.0, 45.0

    events = simulate_bgnbd_events(n_customers=4000, T_total=cal_T + hold_t, seed=11, **true)
    x, t_x, T = _summary(events, cal_T)
    params = fit_bgnbd(x, t_x, T, seed=2)

    pred = conditional_expected_transactions(params, hold_t, x, t_x, T)
    actual = np.array([np.sum((ev > cal_T) & (ev <= cal_T + hold_t)) for ev in events], float)

    rel_err = abs(pred.sum() - actual.sum()) / max(1.0, actual.sum())
    assert rel_err < 0.25
    corr = np.corrcoef(pred, actual)[0, 1]
    assert corr > 0.3
