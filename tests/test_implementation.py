"""Regression tests for protocol, annotated VOCs and coupled simulation."""
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from run_project import one_draw
from src import msh_policy, params, scenarios, simulate, voc_observation, vpop


def test_msh_escalation_holds_and_boundary():
    therapy = msh_policy.MSHDose(3)
    due = np.ones(3, bool)
    normal = np.zeros(3, bool)
    borderline = np.array([True, False, False])
    therapy.visit(70, due, normal, normal)
    np.testing.assert_array_equal(therapy.level, [6, 6, 6])
    therapy.visit(84, due, normal, borderline)
    np.testing.assert_array_equal(therapy.level, [6, 8, 8])
    toxic = np.array([False, True, False])
    therapy.visit(98, due, toxic, normal)
    assert therapy.holding.tolist() == [False, True, False]
    therapy.visit(112, due, normal, normal)
    np.testing.assert_array_equal(therapy.level, [6, 7, 8])
    therapy.visit(168, due, normal, borderline)
    assert therapy.mtd[0]
    therapy.visit(196, due, normal, normal)
    np.testing.assert_array_equal(therapy.level, [6, 8, 10])
    therapy.visit(210, due, toxic, normal)
    therapy.visit(224, due, normal, normal)
    therapy.visit(308, due, normal, normal)
    assert therapy.level[1] == 7
    therapy.visit(392, due, normal, normal)
    assert therapy.mtd[1] and therapy.level[1] == 7


def test_msh_conditional_reticulocyte_cutoffs():
    toxic, pre = msh_policy.classify_counts(
        np.array([4., 4., 4., 4., 4., 2.3]), np.full(6, 200.),
        np.array([9., 8.9, 5.4, 5.3, 4.8, 8.]),
        np.array([77., 77., 310., 310., 310., 200.]), np.full(6, 8.))
    np.testing.assert_array_equal(toxic, [False, True, False, False, True, False])
    np.testing.assert_array_equal(pre, [False, False, False, True, False, True])


def test_pain_marking_preserves_latent_episodes_and_acs():
    rng = np.random.default_rng(1)
    n = 100_000
    intensity, draws, eligible = np.full(n, .3), rng.random((3, n)), np.ones(n, bool)
    common = (intensity, *draws, eligible, .55, .07)
    latent0, visits0, acs0, home0 = voc_observation.observe_episodes(*common, 0., .8)
    latent1, visits1, acs1, home1 = voc_observation.observe_episodes(*common, 1., .8)
    np.testing.assert_array_equal(latent0, latent1)
    np.testing.assert_array_equal(acs0, acs1)
    np.testing.assert_array_equal(visits1 | home1, latent0)
    assert not np.any(visits1 & home1)
    assert visits1.sum() < visits0.sum()
    assert home1.sum() > home0.sum()
    assert abs(visits0.sum() / latent0.sum() - .55) < .01


def test_coupled_pain_only_counts_and_exposure():
    p = {**params.default_params(), "erythroid_model": "reticulocyte_residence",
         "dynamic_imatinib": True, "voc_model": "marked"}
    arms = {k: scenarios.ARMS[k] for k in ("control", "primary_addon")}
    rows = one_draw({"wt": np.empty(180)}, p, 1, 43, 16, posterior=np.array([[3.0, .8, .2]]),
                    scen_subset=["pain_only"], arms_dict=arms)
    data = pd.DataFrame(rows).set_index("arm")
    assert data.vascular_rate.nunique() == data.acs_rate.nunique() == 1
    assert data.loc["primary_addon", "attended_episode_share"] < data.loc["control", "attended_episode_share"]
    assert data.loc["primary_addon", "home_episode_rate"] > data.loc["control", "home_episode_rate"]
    assert 0 < data.loc["primary_addon", "unbound_umol"] < data.loc["primary_addon", "unbound_full_umol"]


def test_planned_hu_stop_changes_next_day_dose():
    p = {**params.default_params(), "des.adherence": 1., "des.dropout": 0.}
    pop = vpop.build_population(120, p, 3., .8, np.random.default_rng(1))
    n = len(pop["wt"])
    streams = simulate.make_streams(n, 56, np.random.default_rng(2))
    basal = simulate.baseline(pop, p, 20.)
    tab = simulate.exposure_tables(pop, p, 0., 24.)
    held = simulate.simulate_arm(pop, p, basal, tab, streams, weeks=8,
                                 apply_holds=False, stop_hu_after_days=28)
    np.testing.assert_array_equal(held["days_off_hu"], 28)
    np.testing.assert_array_equal(held["hu_exposure_lost_pct"], 50.)
    assert held["anc"].mean() > pop["anc"].mean()
