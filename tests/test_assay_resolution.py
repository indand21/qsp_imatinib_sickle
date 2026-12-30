"""Assay planning assumptions, kinetic bounds and precision are different checks."""
from math import comb

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2, t

from assay_resolution import effect_scale, four_hour_change, joint_precision
from band3_kinetics import signal
from design_assay import LIMITS
from src.publication_model import model


def test_random_number_of_usable_pairs():
    label = joint_precision(8, .2, .85, LIMITS)
    assert label["required_pairs"] == 7
    expected = 0.
    for m in (7, 8):
        largest_sd = .10*np.sqrt(m)/t.ppf(.975, m-1)
        approval = chi2.cdf((m-1)*(largest_sd/.2)**2, m-1)
        expected += comb(8, m)*.85**m*.15**(8-m)*approval
    assert label["probability_coverage_and_width"] == pytest.approx(expected)
    assert label["probability_coverage"] == pytest.approx(8*.15*.85**7 + .85**8)
    assert joint_precision(29, .2, .85, LIMITS)["required_pairs"] == 24
    assert joint_precision(30, .2, .85, LIMITS)["probability_coverage_and_width"] > .80
    assert joint_precision(32, .2, .85, LIMITS)["probability_coverage_and_width"] < .80


def test_inadequate_coverage_and_extremes():
    assert joint_precision(5, .1, 1., LIMITS)["probability_coverage_and_width"] == 0.
    assert joint_precision(60, .1, 0., LIMITS)["probability_coverage_and_width"] == 0.
    assert joint_precision(8, .2, 1., LIMITS)["probability_coverage"] == 1.
    with pytest.raises(ValueError):
        joint_precision(10, -.05, .9, LIMITS)


def test_one_matrix_illustration_is_not_the_paired_width():
    out = effect_scale(8, .05, 0., 0.)
    assert out["probability_lower_bound_above_margin"] == pytest.approx(.025)
    target = out["mean_required"]
    assert target == pytest.approx(.057802, abs=1e-6)
    assert effect_scale(8, .05, target+.1, .1)["probability_lower_bound_above_margin"] == pytest.approx(.8)


@pytest.mark.parametrize("speed,instant", [(1., False), (1., True), (6., False)])
def test_integrating_factor_agrees_with_state_solver(speed, instant):
    q = model()
    table = pd.DataFrame({"K": [.5, 3., 20.], "emax": [0., .8, 1.], "ec50": [20., 2., .2]})
    y = four_hour_change(q, table, .04, speed, instant)
    for i, row in table.iterrows():
        test = {**q, "rbc.K": row.K, "mem.emax": row.emax, "mem.ec50": row.ec50}
        np.testing.assert_allclose(y[i], signal(test, .04, [4.], speed, instant)[:, 0],
                                   rtol=0., atol=1e-9)
    assert (y[0] == 0.).all() and (y[2] > y[1]).all()
    if speed == 1. and not instant:
        assert .073 < y[2].max() < .074
        assert y[1].max() < .002
    assert (four_hour_change(q, table, 0.) == 0.).all()


def test_monotonicity_of_parameter_bound_and_concavity():
    q = model()
    x = np.arange(1, 12)
    table = pd.DataFrame({"K": np.linspace(.5, 20., len(x)), "emax": np.linspace(0., 1., len(x)),
                          "ec50": np.linspace(20., .2, len(x))})
    y = four_hour_change(q, table, .04)
    assert np.all(np.diff(y, axis=0) > 0)
    max_x = 20*.04*(1.-np.exp(-4.*2./24.))
    bound = max_x/(.2+max_x)/6.
    assert y.max() < bound < .1
    table.loc[0, "ec50"] = 0.
    with pytest.raises(ValueError):
        four_hour_change(q, table, .04)
