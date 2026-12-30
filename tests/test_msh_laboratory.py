"""Independent arithmetic checks for public MSH laboratory reconstruction."""
import numpy as np
import pandas as pd
import pytest

import diagnose_msh_labs as lab


def test_review_reports_one_randomized_cohort():
    t = lab.read_targets()
    assert len(t) == 17
    assert t.loc[("week10", "retic"), "mean_difference"] == -130
    assert t.loc[("late", "retic"), "mean_difference"] == -69
    assert list(t.loc[("late", "anc"), ["hu_n", "placebo_n"]]) == [119, 120]
    assert list(t.loc[("late", "plt"), ["hu_n", "placebo_n"]]) == [152, 147]
    assert ("week10", "hbf") not in t.index


@pytest.mark.parametrize("key,value", [("hu_mean", 19.4), ("ci_low",-153),
                                        ("unit","%"), ("hu_n",150), ("source_key","A11")])
def test_transcription_errors_fail_closed(key, value, tmp_path):
    records = pd.read_csv(lab.INPUT)
    records.loc[(records.assessment=="week10") & (records.marker=="retic"), key] = value
    path = tmp_path / "mistake.csv"
    records.to_csv(path, index=False)
    with pytest.raises(ValueError):
        lab.read_targets(path)


def test_early_contrast_and_change_preserve_matched_labs():
    # The third HU profile has no late visit, and is extreme at week 10.
    # No one with an unobserved visit may enter the longitudinal difference.
    slots = {}
    for arm in lab.ARMS:
        visits = {"baseline": [300, 325, 360],
                  "week10": [100, 200, 600] if arm == "hu" else [300, 330, 360]}
        for t in lab.LATE:
            visits[t] = [120, 220, np.nan] if arm == "hu" else [290, 320, 350]
        slots[arm] = {v: {k:np.array(values,dtype=float) for k in lab.UNITS}
                      for v, values in visits.items()}
    levels, contrasts, changes = lab.summarize(slots, lab.read_targets(), "test", samples=60)
    assert len(levels)==58 and len(contrasts)==23 and len(changes)==15
    arc = [r for r in changes if r["marker"]=="retic"][0]
    assert arc["observed"]==61
    assert arc["virtual_hu"]==2 and arc["virtual_placebo"]==3
    assert arc["predicted"]==arc["simulation_p05"]==arc["simulation_p95"]==30
    delta = [r for r in contrasts if r["marker"]=="retic" and r["visit"]=="week10"][0]
    assert delta["predicted"]==-30
    assert delta["observed"]==-130


def test_observation_interval_and_independence():
    x = np.arange(20, dtype=float)
    a = lab.summary(x, 10, "hu", 400)
    b = lab.summary(x, 10, "placebo", 400)
    np.testing.assert_array_equal(a[3], lab.summary(x, 10, "hu", 400)[3])
    assert np.std(a[3]-b[3]) > 0
    with pytest.raises(ValueError):
        lab.summary(np.array([1.,np.nan]), 10, "hu", 400)


def test_arc_tolerance_requires_the_direction_as_well_as_the_level():
    assert lab.level_rule("retic", 90, 96, 100, 90)["status"]=="discrepancy"
    assert lab.level_rule("retic", 90, 96, 100, 100)["status"]=="compatible"
    assert lab.level_rule("retic", 92, 96, 100, 90)["direction"]=="not_required"
    assert lab.level_rule("retic", 90, 60, 100, 100)["status"]=="discrepancy"


def test_trial_capture_uses_only_the_last_observed_scheduled_visit():
    obs = np.array([36, 70, 731])
    pop = {k:np.ones(3) for k in lab.UNITS}
    result = dict(obs_days=np.minimum(obs,728), snapshots={})
    for day in lab.DAYS:
        result["snapshots"][day] = {k:np.full(3,float(day)) for k in lab.UNITS}
        result["snapshots"][day]["observed"] = obs>=day
    streams = {"assay":np.zeros((3,728))}
    slots = lab.capture_arm(pop, result, streams, {"assay.cv":.05})
    np.testing.assert_array_equal(slots["last_observed"]["retic"], [28, 70, 728])
    np.testing.assert_array_equal(slots["week10"]["hb"], [np.nan, 70, 70])
    np.testing.assert_array_equal(slots["week90"]["mcv"], [np.nan, np.nan, 630])
    np.testing.assert_array_equal(slots["week104"]["hbf"], [np.nan, np.nan, 728])
    result["snapshots"][70]["observed"][0] = True
    with pytest.raises(AssertionError):
        lab.capture_arm(pop, result, streams, {"assay.cv":.05})
