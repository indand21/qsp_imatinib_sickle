"""Scientific regression tests for the revised analysis."""
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.stats import poisson

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src import calibration, decision, derive, params, scenarios, simulate, vpop
from run_project import one_draw


def test_sustain_screen_matches_count_quantiles_including_upper_bound():
    rng = np.random.default_rng(29)
    lam = rng.uniform(.1, 25, size=3000)
    u = rng.random(len(lam))
    n = poisson.ppf(u, lam)
    np.testing.assert_array_equal(calibration.sustain_eligible(lam, u), (n >= 2) & (n <= 10))


def test_reference_population_flow_and_broader_study_eligibility():
    pop, log = vpop.build_population(500, params.default_params(), 3.2, .7,
                                     np.random.default_rng(22), record_exclusions=True)
    assert log["total_screened"] == sum(
        log[k] for k in ("physiologically_ineligible_unique", "ineligible_prior_voc",
                         "eligible_not_sampled", "retained"))
    assert min(pop["prior_voc"]) >= 2 and max(pop["prior_voc"]) > 10


def test_feedback_and_production_slope_units():
    p = params.default_params()
    slopes = derive.slopes(p)
    for drug, ref in [("hu", "hu.cavg_ref"), ("im", "im.u_ref")]:
        for cell in ("anc", "plt", "ery"):
            g = np.exp(-p[ref] * slopes[f"{cell}.slope_{drug}"])
            multiplier = g if cell == "ery" else g**(1 / p[f"{cell}.gamma"])
            assert multiplier == pytest.approx(p[f"{cell}.supp_{drug}"])


@pytest.mark.parametrize("adherence", [0., 1.])
def test_delivered_drug_and_steady_state_without_holds(adherence):
    p = params.default_params()
    p["des.adherence"] = adherence
    p["des.dropout"] = 0.
    pop = vpop.build_population(50, p, 3., .7, np.random.default_rng(47))
    streams = simulate.make_streams(50, 28, np.random.default_rng(10))
    b = simulate.baseline(pop, p, p["des.hu_mgkg"])
    tab = simulate.exposure_tables(pop, p, 100., 12.)
    r = simulate.simulate_arm(pop, p, b, tab, streams, weeks=4, apply_holds=False)
    np.testing.assert_allclose(r["hu_exposure_lost_pct"], 100 * (1 - adherence))
    np.testing.assert_allclose(r["hu_policy_lost_pct"], 0.)
    np.testing.assert_allclose(r["u_mean"], adherence * tab["u_mean"])
    np.testing.assert_allclose(r["ebar"], adherence * tab["ebar"][:, -1])
    if not adherence:
        for key in ("hb", "anc", "plt", "mcv"):
            np.testing.assert_allclose(r[key], pop[key], atol=1e-10)


def test_holds_begin_after_the_triggering_sample():
    p = params.default_params()
    p.update({"des.adherence": 1., "des.dropout": 0., "sig.anc": 100.})
    pop = vpop.build_population(30, p, 3., .7, np.random.default_rng(43))
    b = simulate.baseline(pop, p, p["des.hu_mgkg"])
    r = simulate.simulate_arm(pop, p, b, simulate.exposure_tables(pop, p, 100., 12.),
                              simulate.make_streams(30, 14, np.random.default_rng(10)), weeks=2)
    np.testing.assert_array_equal(r["signal_day"], 7)
    np.testing.assert_array_equal(r["days_off_hu"], 7)
    np.testing.assert_allclose(r["hu_exposure_lost_pct"], 50.)
    np.testing.assert_allclose(r["u_mean"], .5*r["u_full"])


def test_joint_posterior_and_common_random_numbers():
    p = params.default_params()
    rng = np.random.default_rng(0)
    reference = vpop.build_population(180, p, 2., 1., rng)
    joint = np.array([[2., .55, .10], [4., 1.4, .40]])
    arms = {"control": scenarios.ARMS["control"], "zero": scenarios.ARMS["control"]}
    g = pd.DataFrame(one_draw(reference, p, 0, 880, 6, arms_dict=arms,
                              scen_subset=["combined"], posterior=joint))
    assert (joint == g.loc[0, ["lam_ref", "frailty_shape", "dropout"]].to_numpy()).all(axis=1).any()
    for name in ["lam_ref", "frailty_shape", "dropout", "rate", "signal_risk", "safety_n"]:
        assert g[name].nunique() == 1
    assert g.loc[1, "rate_ratio"] == 1 and g.loc[1, "excess_signal_pp"] == 0.


def test_joint_interval_and_fail_closed_cross_structure_screen():
    draws = pd.DataFrame([
        dict(scenario=s, arm="primary_addon", draw=i, rate_ratio=.7, excess_signal_pp=4.)
        for s in scenarios.SCENARIOS for i in range(20)])
    ci = decision.precision_table(draws)
    assert (ci.joint_mc_lo < 1).all() and (ci.joint_mc_hi == 1).all()
    assert decision.scenario_screen(ci).all_reach_threshold.sum() == 1
    assert not decision.scenario_screen(ci.iloc[:-1]).all_reach_threshold.any()
    ci.loc[0, "joint_fraction"] = 0.1
    assert not decision.scenario_screen(ci).all_reach_threshold.any()
    with pytest.raises(ValueError):
        decision.precision_table(pd.concat([draws, draws.iloc[:1]]))
