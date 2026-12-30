"""Checks for trial inference and sensitivity interpretation."""
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src import sensitivity as sens, trial_power as power


def test_log_rate_variance_matches_participant_influence():
    # Both trials have the same rate. Unequal exposure changes the residuals.
    counts = np.array([[0, 1, 2, 3], [0, 1, 2, 3]])
    followup = np.array([[1., 1., 1., 1.], [.5, .5, 1.5, 1.5]])
    rate, variance = power._log_rate_variance(counts, followup)
    np.testing.assert_allclose(rate, [1.5, 1.5])
    np.testing.assert_allclose(variance, [5 / 27, 1.25 / 27])
    # A change in the unit of time leaves log-rate variance unchanged.
    _, by_day = power._log_rate_variance(counts, 365 * followup)
    np.testing.assert_allclose(by_day, variance)


def test_power_null_under_unequal_followup():
    # Conditional on the design assumptions. A broad tolerance permits
    # ordinary binomial sampling noise and numerical library variations.
    p, low, high, rejects = power._simulate_nb_design(
        125, 4.2, 1., 1.9, .48, n_reps=5000, seed=927,
    )
    assert .037 < p < .063
    assert low < rejects / 5000 == p < high


def test_power_no_events_is_non_rejection():
    p, low, high, rejects = power._simulate_nb_design(
        10, 1e-12, 1., 1., 0., n_reps=20, seed=245,
    )
    assert p == low == rejects == 0
    assert 0 < high < 1


def test_shapley_signed_contributions_sum_to_full_skill(monkeypatch):
    # Group B degrades held-out predictions when group A is already known.
    monkeypatch.setattr(sens, "SHAPLEY_GROUPS", {"A": ["a"], "B": ["b"]})
    skill = {(): 0., ("a",): .8, ("b",): .1, ("a", "b"): .5}
    monkeypatch.setattr(sens, "_fit_conditional_r2", lambda frame, cols, y: skill[tuple(cols)])
    df = pd.DataFrame(dict(scenario="combined", arm="primary_addon",
                           rate_ratio=[.72, .81], excess_signal_pp=[2., 7.]))
    result = sens.compute_shapley_effects(df)
    for _, g in result.groupby("outcome"):
        assert g.shapley_r2.sum() == pytest.approx(g.total_explained_r2.iloc[0])
        assert g.shapley_share_pct.sum() == pytest.approx(100.)
        b = g.set_index("group").loc["B"]
        assert b.shapley_r2 == pytest.approx(-.1)
        assert b.negative_increment_fraction == .5


def test_training_only_kernel_predictions_and_constant_feature():
    x = np.arange(15, dtype=float)
    train, test = np.arange(10), np.arange(10, 15)
    y = x.copy()
    pred = sens._kernel_predict(x[:, None], y, train, test, [(1., .1)])
    y[test] += 100.
    np.testing.assert_allclose(
        pred, sens._kernel_predict(x[:, None], y, train, test, [(1., .1)])
    )
    constant = pd.DataFrame({"x": np.ones(len(x))})
    assert sens._fit_conditional_r2(constant, ["x"], y) == 0.


def test_conditional_summaries_are_endpoint_specific():
    # One of two draws meeting the RR target exceeds the safety ceiling.
    data = {key: np.ones(4) for cols in sens.SHAPLEY_GROUPS.values() for key in cols}
    data.update(scenario="combined", arm="primary_addon", K=[2., 6., 8., 1.],
                rate_ratio=[.7, .75, .9, .85], excess_signal_pp=[5., 7., 8., 1.],
                events_avoided_per_100py=[120., 100., 40., 60.], unbound_umol=.05,
                red_cell_umol=[.1, .2, .3, .4], membrane_effect=[.2, .4, .7, .1])
    voi, summary = sens.compute_voi_and_reversals(pd.DataFrame(data))
    assert (voi.base_joint_prob == .25).all()
    assert summary["n_draws_meeting_benefit"] == 2
    assert summary["n_draws_exceeding_risk"] == 2
    assert summary["apparent_potency_K_over_EC50_median_for_benefit"] == 4.
    assert summary["band3_inhibited_pct_median_for_benefit"] == pytest.approx(30.)
    assert not any("needed" in key for key in summary)
