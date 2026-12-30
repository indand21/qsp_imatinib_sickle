"""Checks for the optional reticulocyte residence model."""
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src import acceptance, erythroid, params, simulate, vpop


@pytest.fixture(scope="module")
def cohort():
    p = params.default_params()
    p.update({"des.adherence": 1.0, "des.dropout": 0.0})
    pop = vpop.build_population(100, p, 3.2, 0.7, np.random.default_rng(81))
    return p, pop


def test_calibration_matches_two_target_moments(cohort):
    p, pop = cohort
    b = simulate.baseline(pop, p, 20.0)
    low = b["k_low_i"] + p["ery.kD"] * b["init"]["D_low"]
    high = b["k_high_i"] + p["ery.kD"] * b["init"]["D_high"]
    fit = erythroid.calibrate_baseline_loss(pop, low, high, b["phi_high0"])

    p_opt = {**p, "erythroid_model": "reticulocyte_residence", **fit}
    b_opt = simulate.baseline(pop, p_opt, 20.0)
    lifetime = acceptance.baseline_rbc_lifespan(b_opt)[pop["genotype"] == 0]
    assert lifetime.mean() == pytest.approx(erythroid.SURVIVAL_MEAN_DAYS)
    assert lifetime.std(ddof=1) == pytest.approx(erythroid.SURVIVAL_SD_DAYS)


def test_stock_flow_units_and_baseline_hbf_fraction(cohort):
    p, pop = cohort
    original = simulate.baseline(pop, p, 20.0)
    p_opt = {**p, "erythroid_model": "reticulocyte_residence"}
    b = simulate.baseline(pop, p_opt, 20.0)
    np.testing.assert_allclose(b["init"]["F"], original["init"]["F"])
    mch = pop["mcv"] * erythroid.MCH_PER_MCV
    arc = (b["B_base"] * b["retic_tau_days"]) / (1e-4 * mch)
    np.testing.assert_allclose(arc, pop["retic"])
    for group in ("low", "high"):
        loss = b[f"k_{group}_i"] + b["kD_i"] * b["init"][f"D_{group}"]
        birth_fraction = 1.0 - b["init"]["F"] if group == "low" else b["init"]["F"]
        np.testing.assert_allclose(loss * b["init"][f"R_{group}"], birth_fraction * b["B_base"])


def test_reticulocyte_lag_matches_exact_step_response(cohort):
    base, pop = cohort
    p = {**base, "erythroid_model": "reticulocyte_residence",
         "ery.gamma": 0.0, "mem.emax": 0.0}
    b = simulate.baseline(pop, p, hu_mgkg=0.0)
    streams = simulate.make_streams(len(pop["hb"]), 7, np.random.default_rng(17))
    no_im = simulate.exposure_tables(pop, p, 0.0, 12.0)
    control = simulate.simulate_arm(pop, p, b, no_im, streams, weeks=1, apply_holds=False)
    np.testing.assert_allclose(control["retic"], pop["retic"], atol=1e-10)
    np.testing.assert_allclose(control["hb"], pop["hb"], atol=1e-10)

    im = simulate.exposure_tables(pop, p, 100.0, 12.0)
    on = simulate.simulate_arm(pop, p, b, im, streams, weeks=1, apply_holds=False)
    remaining_flux = np.exp(-b["slopes"]["ery.slope_im"] * im["u_mean"])
    remaining_resident = np.exp(-7.0 / b["retic_tau_days"])
    expected = pop["retic"] * (remaining_flux + (1.0 - remaining_flux) * remaining_resident)
    np.testing.assert_allclose(on["retic"], expected, atol=1e-9)
    assert np.all(on["retic"] < control["retic"])
