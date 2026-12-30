"""Conditional adult HU fit and model settings for the publication analysis."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from . import adult_hu, exposure, params, simulate

ROOT = Path(__file__).resolve().parents[1]
FIT = ROOT / "publication" / "inputs" / "adult_fit.json"
TRAINING = (("Paule Table 3", 26, 4201), ("Tayo Table 1", 24, 5101))


def previous():
    raw = json.loads((ROOT / "implementation" / "hu_fit.json").read_text(encoding="utf-8"))
    if not raw["optimizer_success"]:
        raise ValueError("Prior HU fit failed")
    return {**params.default_params(), **raw["survival_fit"], **raw["parameters"],
            "erythroid_model": "reticulocyte_residence", "dynamic_imatinib": True, "voc_model": "marked"}


def model():
    return {**previous(), **json.loads(FIT.read_text(encoding="utf-8"))["parameters"],
            "ery.cell_release": True, "ery.release_delay_days": 0., "ery.residence_elasticity": 0.,
            "im.am_pm_correlation": .5}


def mcv_training(p, n=600):
    """Use two HU levels from two development cohorts. No independent cohorts here."""
    training = []
    for name, weeks, seed in TRAINING:
        pop = adult_hu.make_adult_cohort(name, p, n, seed)
        study = adult_hu.COHORTS[name]
        dose = study["dose"] if study["fixed"] else np.clip(study["dose"] * pop["wt"], 500., 2000.)
        c = exposure.hu_cavg(dose, pop["wt"], pop["egfr"], p, cl_eta=pop["hu_cl_eta"], pk_model="paule")
        target = next(value for w, key, value, size in study["targets"] if w == weeks and key == "mcv")
        training.append((pop["mcv"], c, weeks * 7, target))
    return training


def predict_mcv(p, record, beta, gamma):
    """Closed form of the simulator's forward Euler recurrence at constant dose."""
    baseline, c, days, _ = record
    inh = np.clip(beta * c**gamma, 0., .45)
    dt = p["des.dt"]
    decay = (1. - dt * p["paule.mcv_kout"] * (1. - inh))**round(days / dt)
    return np.median(baseline * (1. - inh * decay) / (1. - inh))


def fit_dose_response():
    """Profile MCV dose exponent while anchoring the six-month Paule median.

    HbF and Hb do not depend on MCV in the no-hold fit. Preserve their old
    parameters. With two MCV targets there are no residual degrees of freedom.
    """
    p = previous()
    training = mcv_training(p)
    high, low = training

    def beta(gamma):
        return brentq(lambda b: predict_mcv(p, high, b, gamma) - high[3], .0001, .45)

    def low_error(gamma):
        return predict_mcv(p, low, beta(gamma), gamma) - low[3]

    g = brentq(low_error, .05, 2.5)
    b = beta(g)
    parameters = {"paule.mcv_beta": b, "paule.mcv_gamma": g}

    def residual(z):
        return np.array([predict_mcv(p, r, *np.exp(z)) - r[3] for r in training])
    z = np.log([b, g])
    offsets = np.eye(2) * 1e-5
    jac = np.column_stack([(residual(z + u) - residual(z - u)) / 2e-5 for u in offsets])
    result = dict(parameters=parameters, method="nested bracketing, two aggregate medians",
                  virtual_profiles_per_cohort=len(high[0]), seeds=[x[-1] for x in TRAINING],
                  residuals_fL=residual(z).tolist(), log_parameter_jacobian=jac.tolist(),
                  log_scale_condition_number=float(np.linalg.cond(jac)),
                  limits={"paule.mcv_beta": [.0001, .45], "paule.mcv_gamma": [.05, 2.5]},
                  residual_degrees_of_freedom=0,
                  uncertainty="Sensitivity scenarios only. No visit-level likelihood or parameter SE.")
    profile = pd.DataFrame([dict(gamma=x, beta=beta(x), low_dose_error_fL=low_error(x))
                            for x in sorted([*np.linspace(.05, 2.5, 50), g, p["paule.mcv_gamma"]])])
    return result, profile


def replay(pop, p, schedule, capture_days, seed=608201, baseline_dose=0.):
    """Replay known daily doses in mg/kg/day. The first row is treatment day 1."""
    history = np.asarray(schedule, float)
    n = len(pop["wt"])
    if history.ndim == 1:
        history = np.broadcast_to(history[:, None], (len(history), n))
    if not len(history) or history.shape != (len(history), n):
        raise ValueError("Expected at least one day and one dose per person")
    # Use an exact day count even for visits that do not fall at weekly boundaries.
    weeks = (len(history) + 6) // 7
    if any(d > len(history) for d in capture_days):
        raise ValueError("Cannot capture days beyond the last recorded dose")
    if weeks * 7 != len(history):
        history = np.pad(history, ((0, 7 * weeks - len(history)), (0, 0)), mode="edge")
    q = {**p, "des.adherence": 1., "des.dropout": 0., "voc_model": "unused"}
    b0 = simulate.baseline(pop, q, baseline_dose)
    b = simulate.initiate_hu(pop, q, b0, 20. * pop["wt"])
    streams = simulate.make_streams(n, 7 * weeks, np.random.default_rng(seed))
    return simulate.simulate_arm(pop, q, b, simulate.exposure_tables(pop, q, 0., 24.), streams,
                                 weeks=weeks, capture_days=capture_days, apply_holds=False,
                                 hu_history_mgkg=history)["snapshots"]


if __name__ == "__main__":
    fit, profile = fit_dose_response()
    FIT.parent.mkdir(parents=True, exist_ok=True)
    FIT.write_text(json.dumps(fit, indent=2) + "\n", encoding="utf-8")
    profile.to_csv(FIT.with_name("mcv_profile.csv"), index=False)
    print(json.dumps(fit, indent=2))
