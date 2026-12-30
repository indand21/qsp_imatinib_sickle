"""PK identities independent of clinical calibration or trial outcomes."""
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src import exposure as ex, params


def test_imatinib_equal_rates_match_analytical_limit_from_both_sides():
    dose, tau, v, k = 100.0, 12.0, 10.0, 0.61
    ka = k + np.array([-1e-12, 0.0, 1e-12])
    c, t = ex.im_steady_state_profile(dose, tau, np.full(3, v * k), np.full(3, v), ka)
    # At ka = ke, each dose contributes (dose/V)*k*t*exp(-k*t).
    ages = t[:, None] + tau * np.arange(30)
    expected = dose / v * (k * ages * np.exp(-k * ages)).sum(axis=1)
    np.testing.assert_allclose(c, np.broadcast_to(expected, c.shape), rtol=1e-10)


@pytest.mark.parametrize("tau", [12.0, 24.0])
def test_imatinib_interval_mass_balance(tau):
    cl = np.array([14.3, 6.1, 6.1])
    v = np.array([347.0, 10.0, 10.0])
    ka = np.array([0.61, 0.61, 0.19])
    dose = 100.0
    c, _ = ex.im_steady_state_profile(dose, tau, cl, v, ka, n=16384)
    # On an endpoint-excluded periodic grid the full trapezoid is tau * mean.
    np.testing.assert_allclose(cl * tau * c.mean(axis=1), dose, rtol=1e-7)


@pytest.mark.parametrize("mode", ["pressiat", "paule"])
def test_hu_periodic_mass_balance(mode):
    p = params.default_params()
    dose, tau, wt, egfr = 1000.0, 24.0, 61.0, 112.0
    _, c = ex.hu_two_compartment(dose, tau, wt, egfr, p, pk_model=mode,
                                  n_per_interval=480, n_intervals=200)
    cl = ex.hu_clearance(wt, egfr, p, pk_model=mode)
    np.testing.assert_allclose(cl * tau * c.mean(), dose, rtol=2e-4)


def test_agp_binding_conserves_total_drug_at_trace_and_saturating_levels():
    p = params.default_params()
    agp = np.array([0.4, 1.1, 3.2])
    total = np.tile([0.0, 1e-14, 0.1, 1.18, 100.0], (len(agp), 1))
    free = ex.im_unbound_haouala(total, agp, p)
    kd = p["im.kd_agp_ngml"] / p["im.mw"]
    bound = (agp[:, None] * 1e6 / p["im.agp_mw"]) * free / (kd + free)
    assert np.all((0 <= free) & (free <= total))
    np.testing.assert_allclose(free + bound, total, rtol=1e-12, atol=0)


@pytest.mark.parametrize("ke", [1e-6, 4.0, 500.0])
def test_periodic_red_cell_exchange_preserves_mean_and_wraps(ke):
    p = {**params.default_params(), "rbc.ke": ke}
    tau = 12.0
    free = np.random.default_rng(7).uniform(0.0, 0.2, size=(4, 96))
    rbc = ex.red_cell_profile(free, tau, p)
    np.testing.assert_allclose(rbc.mean(axis=1), p["rbc.K"] * free.mean(axis=1),
                               rtol=1e-12)
    decay = np.exp(-ke / 24.0 * tau / free.shape[1])
    next_rbc = decay * rbc + (1 - decay) * p["rbc.K"] * free
    np.testing.assert_allclose(next_rbc, np.roll(rbc, -1, axis=1), rtol=1e-12)
