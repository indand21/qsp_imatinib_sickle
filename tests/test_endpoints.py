"""Hand calculations for the discrete Aalen-Johansen first-event estimator."""
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.endpoints import first_event, signal_risk


def cohort(days, last, deaths):
    return dict(first_voc_day=np.asarray(days), obs_days=np.asarray(last, dtype=float),
                deaths=np.asarray(deaths, dtype=bool))


def test_events_death_and_censoring_tied_on_same_day():
    # At day 2, six at risk, two VOCs, one death and one end-of-day censor.
    # At day 4, two at risk and one VOC. Event-free mass before day 4 is 3/6.
    res = cohort([2, 2, -1, -1, 4, -1], [5, 5, 1, 2, 5, 5], [0, 0, 1, 0, 0, 0])
    incidence, median = first_event(res, "first_voc_day")
    assert incidence == pytest.approx(2 / 6 + (3 / 6) * (1 / 2))
    assert median == 4


def test_withdrawal_censors_after_last_observed_day():
    # The first subject leaves before day 3. The second has an event on the
    # last observed day, so incidence reaches 1/2 rather than the crude 1/3.
    res = cohort([-1, 3, -1], [1, 3, 7], [0, 0, 0])
    assert first_event(res, "first_voc_day") == pytest.approx((0.5, 3))


@pytest.mark.parametrize("dtype", [bool, int])
def test_day_one_death_competes_even_with_no_observed_days(dtype):
    res = cohort([-1, 1, -1], [0, 1, 2], [1, 0, 0])
    res["deaths"] = res["deaths"].astype(dtype)
    incidence, median = first_event(res, "first_voc_day")
    assert incidence == pytest.approx(1 / 3)
    assert np.isnan(median)


def test_death_after_first_event_never_counts_twice():
    res = cohort([1, 3, 4, -1], [1, 5, 5, 5], [1, 0, 0, 0])
    assert first_event(res, "first_voc_day") == pytest.approx((0.75, 3))


def test_signal_risk_excludes_preexisting_abnormalities_only_for_signal():
    res = cohort([1, -1, 2, 3], [5, 5, 5, 5], [0, 0, 0, 0])
    res["signal_day"] = np.array([1, 2, -1, -1])
    eligible = np.array([False, True, True, True])
    assert signal_risk(res, eligible) == pytest.approx(1 / 3)
    assert first_event(res, "first_voc_day") == pytest.approx((0.75, 2))


def test_no_events_is_zero_incidence_but_median_is_unreached():
    res = cohort([-1, -1], [7, 14], [0, 0])
    incidence, median = first_event(res, "first_voc_day")
    assert incidence == 0.0
    assert np.isnan(median)


def test_empty_risk_set_is_missing_instead_of_zero():
    res = cohort([1, -1], [1, 2], [0, 0])
    assert np.isnan(first_event(res, "first_voc_day", np.array([False, False]))).all()
    immediate_censor = cohort([-1, -1], [0, 0], [0, 0])
    assert np.isnan(first_event(immediate_censor, "first_voc_day")).all()


@pytest.mark.parametrize("day,last", [(11, 10), (1, 0), (-1, -1)])
def test_event_outside_observed_follow_up_is_rejected(day, last):
    with pytest.raises(ValueError):
        first_event(cohort([day], [last], [0]), "first_voc_day")
