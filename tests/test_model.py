"""
Comprehensive regression and scientific verification test suite.

Run with:
    pytest -q
"""
import pathlib, sys
import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src import (
    params as PM, vpop as VP, simulate as SIM, exposure as EX,
    scenarios as SC, derive, trial_power as TP,
)


@pytest.fixture(scope="module")
def setup():
    p = PM.default_params()
    lam_ref, shape, _, _, drop = VP.calibrate_baseline_rate(p, n=40_000)
    p["des.dropout"] = drop
    pop = VP.build_population(200, p, lam_ref, shape, np.random.default_rng(1))
    streams = SIM.make_streams(200, 364, np.random.default_rng(2))
    return p, pop, streams


def test_provenance_does_not_promote_structural_assumptions_to_observations():
    for key in ("ev.beta_S", "ev.beta_D", "ery.supp_hu", "ery.supp_im", "ery.ec50_hu", "rbc.K"):
        assert PM.PROVENANCE[key] == "assumption"
    assert all(PM.SOURCES.values())


def test_pk_matches_proposal_illustrative_and_widmer():
    p = PM.default_params()
    cavg = 200.0 / (p["im.cl"] * 24.0)
    assert abs(cavg - 0.583) < 0.01
    assert abs(cavg * 1000.0 / p["im.mw"] - 1.18) < 0.02
    assert abs(cavg * 1000.0 / p["im.mw"] * p["im.fu"] - 0.059) < 0.002


def test_pressiat_renal_hu_pk_reproduction():
    p = PM.default_params()
    for egfr, ref_auc in ((112.0, 136.0), (47.0, 228.0), (138.0, 107.0)):
        t, c = EX.hu_two_compartment(1000.0, 24.0, 61.0, egfr, p, pk_model="pressiat")
        auc = float(np.trapezoid(c, t))
        assert abs(auc / ref_auc - 1.0) < 0.10


def test_paule_alternative_hu_pk_reproduction():
    p = PM.default_params()
    t, c = EX.hu_two_compartment(1000.0, 24.0, 70.0, 112.0, p, pk_model="paule")
    auc = float(np.trapezoid(c, t))
    ref = 1000.0 / p["hu_paule.cl"]
    assert abs(auc / ref - 1.0) < 0.10


def test_imatinib_auc_and_haouala_agp_binding():
    p = PM.default_params()
    c, t = EX.im_steady_state_profile(100.0, 12.0, np.array([p["im.cl"]]),
                                      np.array([p["im.v"]]), p["im.ka"], n=4000)
    auc24 = float(np.trapezoid(c[0], t) * 2.0)
    assert abs(auc24 / (200.0 / p["im.cl"]) - 1.0) < 0.01

    # Haouala 2013 nonlinear binding: higher AGP lowers free concentration
    cu_lo_agp = EX.im_unbound_haouala(np.array([1.18]), np.array([0.52]), p)[0]
    cu_hi_agp = EX.im_unbound_haouala(np.array([1.18]), np.array([1.50]), p)[0]
    assert cu_lo_agp > cu_hi_agp > 0.0
    assert 0.04 <= (cu_lo_agp / 1.18) <= 0.06


def test_cyp3a_and_active_metabolite_modulation():
    p = PM.default_params()
    pop = {"wt": np.ones(5) * 61.0, "agp": np.ones(5) * 0.8,
           "im_cl": np.ones(5) * 14.3, "im_v": np.ones(5) * 347.0}
    rc_base = SIM.red_cell_exposure(pop, p, 100.0, 12.0)
    p_met = dict(p); p_met["im.met_frac"] = 0.15
    rc_met = SIM.red_cell_exposure(pop, p_met, 100.0, 12.0)
    assert np.allclose(rc_met["u_mean"], rc_base["u_mean"] * 1.15, rtol=1e-4)

    p_inh = dict(p); p_inh["im.cyp3a_scale"] = 0.714
    rc_inh = SIM.red_cell_exposure(pop, p_inh, 100.0, 12.0)
    assert rc_inh["u_mean"].mean() > rc_base["u_mean"].mean() * 1.35


def test_zero_dose_returns_exact_zero_and_paired_identity(setup):
    p, pop, streams = setup
    b = SIM.baseline(pop, p, p["des.hu_mgkg"])
    a = SIM.simulate_arm(pop, p, b, SIM.exposure_tables(pop, p, 0.0, 24.0), streams)
    c = SIM.simulate_arm(pop, p, b, SIM.exposure_tables(pop, p, 0.0, 12.0), streams)
    assert np.array_equal(a["events"], c["events"])
    assert np.array_equal(a["signal"], c["signal"])
    assert np.allclose(a["hb"], c["hb"], rtol=0, atol=0)


def test_control_arm_equilibrium_and_positivity(setup):
    p, pop, streams = setup
    b = SIM.baseline(pop, p, p["des.hu_mgkg"])
    r = SIM.simulate_arm(pop, p, b, SIM.exposure_tables(pop, p, 0.0, 24.0), streams,
                         record_weekly=True)
    w = r["weekly"]
    for key in ("hb", "hbf", "anc", "plt", "mcv"):
        assert abs(w[-1][key] / w[0][key] - 1.0) < 0.05, key

    r_im = SIM.simulate_arm(pop, p, b, SIM.exposure_tables(pop, p, 100.0, 12.0), streams)
    for key in ("hb", "anc", "plt", "retic", "mcv"):
        assert r_im[key].min() > 0.0, key


def test_marrow_stress_overrides_are_not_noops(setup):
    p, pop, streams = setup
    tab = SIM.exposure_tables(pop, p, 100.0, 12.0)
    p_no, _ = SC.apply_overrides(p, SC.STRESS["marrow"]["no imatinib suppression"])
    p_2x, _ = SC.apply_overrides(p, SC.STRESS["marrow"]["double imatinib slope"])

    sl_no = derive.slopes(p_no)
    sl_base = derive.slopes(p)
    sl_2x = derive.slopes(p_2x)
    assert sl_no["anc.slope_im"] == 0.0
    assert abs(sl_2x["anc.slope_im"] - 2.0 * sl_base["anc.slope_im"]) < 1e-12

    r_no = SIM.simulate_arm(pop, p_no, SIM.baseline(pop, p_no, p["des.hu_mgkg"]), tab, streams)
    r_base = SIM.simulate_arm(pop, p, SIM.baseline(pop, p, p["des.hu_mgkg"]), tab, streams)
    r_2x = SIM.simulate_arm(pop, p_2x, SIM.baseline(pop, p_2x, p["des.hu_mgkg"]), tab, streams)
    assert r_no["anc"].mean() > r_base["anc"].mean() > r_2x["anc"].mean()


def test_structural_toggles_and_hu_withdrawal(setup):
    p, pop, streams = setup
    tab0 = SIM.exposure_tables(pop, p, 0.0, 24.0)
    tab1 = SIM.exposure_tables(pop, p, 100.0, 12.0)

    # HU withdrawal lowers HbF & MCV and raises ANC
    on = SIM.simulate_arm(pop, p, SIM.baseline(pop, p, p["des.hu_mgkg"]), tab0, streams)
    b_off = SIM.baseline(pop, p, p["des.hu_mgkg"]); b_off["cavg_hu0"] *= 0.0
    off = SIM.simulate_arm(pop, p, b_off, tab0, streams)
    assert off["hbf"].mean() < on["hbf"].mean()
    assert off["mcv"].mean() < on["mcv"].mean()
    assert off["anc"].mean() > on["anc"].mean()

    # Zero injury resolution (kl=0), homogeneous HbF, shared pool, and policies run cleanly
    for ov in (
        {"inj.kl": 0.0},
        {"hbf_dist": "homogeneous"},
        {"marrow.shared_pool": 0.5},
        {"policy": "hold_hu_only"},
        {"policy": "resume_both"},
        {"monitoring": "monthly"},
    ):
        q, _ = SC.apply_overrides(p, ov)
        rq = SIM.simulate_arm(pop, q, SIM.baseline(pop, q, q["des.hu_mgkg"]), tab1, streams)
        assert np.isfinite(rq["hb"]).all() and rq["hb"].min() > 0.0


def test_trial_power_calibration_and_monotonicity():
    p_null, lo, hi, _ = TP._simulate_nb_design(200, 4.0, 1.00, 1.2, 0.35, n_reps=1000, seed=7)
    assert 0.03 <= p_null <= 0.07
    p_25_lo, _, _, _ = TP._simulate_nb_design(100, 4.0, 0.75, 1.2, 0.35, n_reps=500, seed=8)
    p_25_hi, _, _, _ = TP._simulate_nb_design(300, 4.0, 0.75, 1.2, 0.35, n_reps=500, seed=9)
    assert p_25_hi > p_25_lo > p_null
