"""Independent checks on version comparisons and the post-lock diary sensitivity."""
import numpy as np
import pandas as pd
import pytest

from compare_publication import compare_table, compare_runs
from evaluate_attendance import (CASES, POST, implied_attendance, model, options, prepare,
                                 read, reporting_limits, simulate_pair, study_fraction, summarize)
from mechanism_diagnostics import attendance
from run_publication import run_pair


def small():
    return pd.DataFrame(dict(arm=["a", "b"], count=[1, 2], label=["A", "B"],
                             joint=[True, False], estimate=[.7, np.nan]))


def test_comparison_reorders_by_identity_and_accepts_numerical_roundoff():
    reference = small()
    repeated = reference.iloc[::-1].copy()
    repeated.loc[0, "estimate"] += 5e-14
    result = compare_table(reference, repeated, ["arm"])
    assert result["changed_float_fields"] == ["estimate"]
    assert result["changed_float_cells"] == 1
    assert 0 < result["max_abs_error"] < 1e-10
    assert result["exact_fields"] == 4


@pytest.mark.parametrize("key,idx,value", [
    ("count", 1, 3), ("joint", 0, False), ("arm", 0, "b"), ("label", 0, "C"),
    ("estimate", 0, 0.70000001), ("estimate", 0, np.nan), ("estimate", 1, 0.),
    ("estimate", 0, np.inf)])
def test_detect_differences_in_fields(key, idx, value):
    altered = small()
    altered.loc[idx, key] = value
    with pytest.raises((ValueError, AssertionError)):
        compare_table(small(), altered, ["arm"])


def test_reject_self_comparison(tmp_path):
    with pytest.raises(ValueError, match="different simulation"):
        compare_runs(tmp_path, tmp_path)


def test_capture_formula_and_attendance_threshold():
    q = model()
    r = study_fraction()
    assert r == pytest.approx(.359)
    for v in (.5, 1., 2.):
        p = implied_attendance(r, v)
        assert p / (p + (1 - p) * v) == pytest.approx(r)
    result = reporting_limits(q, r)
    assert len(result) == 8
    assert result.iloc[-1].baseline_care == pytest.approx(.55)
    for row in result.itertuples():
        b = row.baseline_care
        expected = attendance(1., row.required_shift_if_latent_unchanged, b, q["ev.p_acs"])
        assert expected / b == pytest.approx(.75)
        assert row.attendance_ratio_min * row.maximum_latent_ratio_at_target == pytest.approx(.75)


@pytest.mark.parametrize("r,v", [(0, 1), (1, 1), (.35, 0), (.35, -1), (.35, np.inf)])
def test_impossible_reporting_ratios(r, v):
    with pytest.raises(ValueError):
        implied_attendance(r, v)


def test_invalid_fixed_episode_conditions():
    q = model()
    with pytest.raises(ValueError):
        options("fixed_episodes", q, .03)
    with pytest.raises(ValueError):
        options("fixed_episodes", {**q, "des.inf_drop_voc": 1.}, .359)


def test_same_adults_and_histories_but_different_event_capture():
    q = model()
    p = study_fraction()
    post = read(POST)[["lam_ref", "frailty_shape", "dropout"]].to_numpy()
    ref = pd.DataFrame(run_pair("reference", {}, 0, 0, 120, post, q))
    alt = pd.DataFrame([row for case in CASES for row in simulate_pair(1, 0, q, post, p, 120, case)])
    combined = prepare(alt, ref, q, p)
    estimates, shifts = summarize(combined)
    fixed = estimates[(estimates.slope == "all") & (estimates.variant == "fixed_episodes")].iloc[0]
    original = estimates[(estimates.slope == "all") & (estimates.variant == "reference")].iloc[0]
    assert fixed.control_rate < original.control_rate
    assert fixed.control_vascular_rate == original.control_vascular_rate
    assert fixed.vascular_rr == original.vascular_rr
    assert shifts[shifts.endpoint == "excess_signal_pp"].median_change.eq(0).all()
    alt.loc[alt.variant == "fixed_episodes", "acs_count"] += 1
    with pytest.raises(ValueError, match="unchanged acs_count"):
        prepare(alt, ref, q, p)
    combined.loc[combined.variant == "fixed_episodes", "joint"] = ~combined.joint
    with pytest.raises(ValueError, match="threshold labels"):
        summarize(combined)


def test_equal_baseline_recovers_locked_counts_under_both_conventions():
    q = model()
    for case in CASES:
        k, changes = options(case, q, q["ev.p_care"])
        assert k == 1.
        assert changes.get("ev.p_acs", q["ev.p_acs"]) == pytest.approx(q["ev.p_acs"])
        assert changes["ev.p_care"] == q["ev.p_care"]
