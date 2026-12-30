"""Verify the drug amount, binding and effect-site calculations."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from src import exposure, params
from src.dynamic_exposure import ImatinibPK


def model(tau=12, *, mode="power", step=1, unusual_rates=False):
    p = params.default_params()
    p["im_bind_model"] = mode
    if unusual_rates:
        # Subject 0 has identical elimination and absorption rates.
        p["im.ka"] = 0.1
    pop = {
        "im_cl": np.array([20.0, 14.3, 11.2]),
        "im_v": np.array([200.0, 347.0, 415.0]),
        "agp": np.array([0.65, 0.8, 1.3]),
    }
    return ImatinibPK(pop, p, 100.0, tau, step_h=step), p, pop


@pytest.mark.parametrize("tau", [12, 24])
@pytest.mark.parametrize("mode", ["power", "haouala", "constant_clu"])
def test_repeated_dosing_converges_to_periodic_pk(tau, mode):
    pk, p, pop = model(tau, mode=mode)
    masks = (True, True) if tau == 12 else (True,)
    for _ in range(30):
        got = pk.step(*masks)
    np.testing.assert_allclose(got["c_tot_mean"], pk.dose_mg / (tau * pop["im_cl"]), rtol=1e-8)
    cp, _ = exposure.im_steady_state_profile(pk.dose_mg, tau, pop["im_cl"], pop["im_v"], p["im.ka"], n=2400)
    u = exposure.compute_unbound_profile(cp, pop["agp"], p)
    rbc = exposure.red_cell_profile(u, tau, p)
    np.testing.assert_allclose(got["u_mean"], u.mean(axis=1), rtol=0.006)
    np.testing.assert_allclose(got["c_rbc"], rbc.mean(axis=1), rtol=0.006)
    np.testing.assert_allclose(got["ebar"], exposure.membrane_effect(rbc, p), rtol=0.006)
    np.testing.assert_allclose(got["epain"], exposure.pain_effect_profile(u, p), rtol=0.006)


def test_single_dose_and_unequal_dose_adherence_conserve_parent_mass():
    pk, _, _ = model()
    am = np.array([True, True, False])
    pm = np.array([True, False, True])
    first = pk.step(am, pm)
    eliminated = first["c_tot_mean"] * pk.cl * 24.0
    np.testing.assert_allclose(pk.gut_mg + pk.central_mg + eliminated, [200.0, 100.0, 100.0])
    assert first["c_tot_mean"][1] > first["c_tot_mean"][2]
    for _ in range(30):
        day = pk.step(False, False)
        eliminated += day["c_tot_mean"] * pk.cl * 24.0
    np.testing.assert_allclose(pk.gut_mg + pk.central_mg + eliminated, [200.0, 100.0, 100.0])
    np.testing.assert_allclose(pk.central_mg, 0.0, atol=1e-5)


def test_washout_persists_after_first_hold_and_declines():
    pk, _, _ = model()
    for _ in range(30):
        steady = pk.step(True, True)
    previous = steady
    for _ in range(7):
        off = pk.step(False, False)
        for field in ("u_mean", "c_rbc", "ebar", "epain"):
            assert np.all((off[field] > 0.0) & (off[field] < previous[field]))
        previous = off
    assert np.all(off["u_mean"] < 0.02 * steady["u_mean"])


def test_dose_timing_and_equal_rates_against_independent_ode_solver():
    pk, p, pop = model(step=0.125, mode="haouala", unusual_rates=True)
    # No morning dose for subject 0. Drug enters the depot 12 hours later.
    o = pk.step([False, True, False], [True, False, False])
    ka = p["im.ka"]
    k = p["rbc.ke"] / 24.0
    cl, vol, agp = (pop[name][0] for name in ("im_cl", "im_v", "agp"))

    def rhs(_, state):
        gut, central, rbc, *_ = state
        ct = central / vol
        u = exposure.im_unbound_haouala(ct * 1000.0 / p["im.mw"], agp, p)
        return (-ka * gut, ka * gut - cl * ct, k * (p["rbc.K"] * u - rbc), ct, u, rbc,
                p["mem.emax"] * rbc / (p["mem.ec50"] + rbc), u / (p["ev.pain_ec50"] + u))

    numerical = solve_ivp(rhs, (12.0, 24.0), [100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                          method="DOP853", rtol=1e-12, atol=1e-13).y[:, -1]
    np.testing.assert_allclose([pk.gut_mg[0], pk.central_mg[0]], numerical[:2], rtol=1e-10)
    np.testing.assert_allclose(pk.rbc_umol[0], numerical[2], rtol=1e-4)
    fields = ("c_tot_mean", "u_mean", "c_rbc", "ebar", "epain")
    np.testing.assert_allclose([o[f][0] for f in fields], numerical[3:] / 24.0, rtol=1e-4)
    assert all(o[f][2] == 0.0 for f in fields)


def test_schedule_requires_correct_masks_and_finite_step():
    pk, p, pop = model()
    with pytest.raises(ValueError, match="evening"):
        pk.step(True)
    qd, _, _ = model(tau=24)
    with pytest.raises(ValueError, match="single"):
        qd.step(True, True)
    with pytest.raises(ValueError, match="divide"):
        ImatinibPK(pop, p, 100.0, 12.0, step_h=5.0)
