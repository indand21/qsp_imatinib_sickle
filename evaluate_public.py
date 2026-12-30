"""Repeat the public adult HU comparisons without using them to adjust the locked model."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from src import adult_hu, params, simulate, vpop
from src.publication_model import ROOT, model, previous, replay, TRAINING

OUT = ROOT / "publication" / "evaluation"
SOURCE = ROOT / "publication" / "inputs" / "public_hu.csv"
LABS = list(adult_hu.LAB_UNITS)
LIMIT = dict(hb=1., hbf=3., mcv=5., anc=1.)
SEED = 19022


def anchor(x, loc, mean, lo, hi):
    """Match a marginal location, keeping ranks and applying biological bounds."""
    statistic = np.mean if mean else np.median
    if not lo < loc < hi or np.any(x <= 0):
        raise ValueError("Incompatible baseline")
    factor = brentq(lambda r: statistic(np.clip(x*r, lo, hi)) - loc, 0., 1000.)
    return np.clip(factor*x, lo, hi)


def cohort(g, p, n, seed):
    r = g.iloc[0]
    overrides = {}
    for k in LABS:
        if pd.isna(r[k]) or (k == "retic" and r.study == "mDOT"):
            continue
        kind, _, sd, _, _ = vpop.MARGINALS[k]
        if r.summary == "mean":
            sd = float(r[k+"_spread"]) / (r[k] if kind == "lognorm" else 1.)
        else:
            # Positive baseline IQR only, before any change is measured.
            lo, hi = map(float, r[k+"_spread"].split("-"))
            sd = (np.sqrt(np.expm1((np.log(hi/lo) / 1.349)**2)) if kind == "lognorm"
                  else (hi-lo) / 1.349)
        bounds = {"hb": (5.8, 14.), "mcv": (55., 135.), "hbf": (2.28, 28.6),
                  "anc": (1.5, 25.), "plt": (80., 1200.), "retic": (30., 900.)}
        overrides[k] = (kind, r[k], sd, *bounds[k])
    if r.study == "Lemonne":
        overrides.update(wt=("lognorm", 61.9, 12.7/61.9, 38., 115.),
                         age=("norm", 38.3, 11.8, 18., 65.))
    if r.study == "Bartolucci":
        overrides.update(egfr=("norm", 124.5, 20/1.349, 60., 200.),
                         age=("norm", 35., 8.67, 18., 65.))
    pop = vpop.build_population(n, p, 3., .8, np.random.default_rng(seed),
                                 min_prior_voc=0, marginal_overrides=overrides, hbss_only=True)
    for k in overrides.keys() & set(LABS):
        pop[k] = anchor(pop[k], r[k], r.summary == "mean", *overrides[k][-2:])
    return pop


def dose_sequence(g, n, seed, pattern="constant_between_visits"):
    """Treat reported dose as representative of the interval ending at that visit."""
    days = int(g.day.max())
    out = np.zeros((days, n))
    start = 0
    z = np.random.default_rng(seed).normal(size=n)
    last = None
    for row in g.iloc[1:].itertuples():
        dose = np.full(n, row.dose_mgkg_day)
        if pattern == "dispersed" and np.isfinite(row.dose_sd):
            dose = anchor(np.clip(dose + z * row.dose_sd, 1., 35.), row.dose_mgkg_day,
                          True, 1., 35.)
        if pattern == "previous_visit" and last is not None:
            out[start:row.day] = last
        else:
            out[start:row.day] = dose
        start, last = row.day, dose
    return out


def comparison(key, initial, final, method, obs, target_baseline, inds):
    """Match published summary types including within-person change and ratio of means."""
    if method == "median_change":
        y = final - initial
        pred = np.median(y)
        samples = np.median(y[inds], axis=1)
        base = 0.
    elif method == "ratio_of_means":
        pred = final.mean() / initial.mean()
        samples = final[inds].mean(axis=1) / initial[inds].mean(axis=1)
        obs = obs / target_baseline
        base = 1.
    else:
        statistic = np.mean if method == "mean" else np.median
        pred, samples = statistic(final), statistic(final[inds], axis=1)
        base = target_baseline
    lower, upper = np.quantile(samples, [.05, .95])
    unit = adult_hu.LAB_UNITS[key] if method != "ratio_of_means" else "fraction of baseline mean"
    if method == "median_change" and key == "hbf":
        unit = "percentage points"
    # Published per-dL count labels are ambiguous. No dimensional gate on those rows.
    tol = LIMIT.get(key, .25 * abs(obs)) if method != "ratio_of_means" else np.nan
    direction = key != "retic" or abs(obs/base - 1) < .1 or np.sign(obs-base) == np.sign(pred-base)
    status = ("relative diagnostic only" if np.isnan(tol) else
              "compatible" if (abs(pred-obs) <= tol and direction) else "discrepancy")
    return dict(marker=key, measure=method, unit=unit, observed=obs, predicted=pred,
                error=pred-obs, simulation_p05=lower, simulation_p95=upper,
                in_conditional_interval=lower <= obs <= upper, tolerance=tol, status=status)


def new_checks(q, n=2000, samples=2000):
    data = pd.read_csv(SOURCE)
    all_results = []
    for i, (label, g) in enumerate(data.groupby("group", sort=False)):
        g = g.sort_values("day")
        initial = g.iloc[0]
        pop = cohort(g, q, n, SEED+i)
        modes = [("prior", previous()), ("cell_count_only", {**previous(), "ery.cell_release": True}),
                 ("reference", q), ("variable_residence", {**q, "ery.residence_elasticity": 1.}),
                 ("other_HU_PK", {**q, "hu_pk_model": "pressiat"})]
        if initial.study == "Lemonne":
            modes += [("previous_visit", q), ("dispersed", q)]
        for variant, par in modes:
            schedule = dose_sequence(g, n, SEED + i + 17, variant)
            packed = replay(pop, {**par, "hu_pk_model": "paule" if variant != "other_HU_PK" else "pressiat"},
                            schedule, g.day.iloc[1:].tolist())
            for row in g.iloc[1:].to_dict("records"):
                rng = np.random.default_rng([SEED, i])
                inds = rng.integers(0, n, (samples, row["n"]))
                for key in LABS:
                    if pd.isna(row[key]):
                        continue
                    case = dict(group=label, day=row["day"], model=variant, nominal_n=row["n"],
                                baseline=initial[key], label_unit_issue=False,
                                dose_mgkg_day=row["dose_mgkg_day"], source=row["source"])
                    if initial.study == "mDOT" and key == "retic":
                        all_results.append(dict(**case, marker=key, observed=row[key], measure=row["summary"],
                                                status="unevaluable unit", unit="unspecified"))
                        continue
                    method = row["summary"]
                    if initial.study == "Lemonne" and key in ("retic", "plt", "anc"):
                        method, case["label_unit_issue"] = "ratio_of_means", True
                    if initial.study == "mDOT" and key == "anc":
                        case["label_unit_issue"] = True
                    result = comparison(key, pop[key], packed[row["day"]][key], method,
                                        row[key], initial[key], inds)
                    if initial.study == "mDOT" and key == "anc":
                        # Baseline table is scaled by 10^3/µL, change table lacks the multiplier.
                        result["status"] = "scale assumption only"
                    all_results.append(dict(**case, **result))
    return pd.DataFrame(all_results)


def former_checks(q):
    rows = []
    for name, seed in [("Paule Table 3", 4201), ("Tayo Table 1", 5101), ("Hebert Table 1 group B", 5100)]:
        study = adult_hu.COHORTS[name]
        n = 600
        pop = adult_hu.make_adult_cohort(name, q, n, seed)
        days = study["weeks"]*7
        dose = study["dose"] if study["fixed"] else np.clip(study["dose"] * pop["wt"], 500., 2000.)
        schedule = np.broadcast_to(dose / pop["wt"], (days, n)).copy()
        schedule[study.get("stop_after", days):] = 0.
        visits = sorted({w*7 for w, *_ in study["targets"]})
        for variant, p in [("prior", previous()), ("reference", q), ("variable_residence", {**q, "ery.residence_elasticity": 1.})]:
            hist = replay(pop, {**p, "hu_pk_model": "paule"}, schedule, visits)
            for week, key, observed, count in study["targets"]:
                ids = np.random.default_rng([seed, count]).integers(0, n, (2000, count))
                summary = comparison(key, pop[key], hist[week*7][key], "median", observed,
                                     study["baseline"][key], ids)
                fitted = ((name.startswith("Paule") and key in ("hbf", "hb", "mcv"))
                          or (name.startswith("Tayo") and key == "mcv" and week == 24))
                rows.append(dict(group=name, model=variant, day=week*7, nominal_n=count,
                                 role="development target" if fitted else "previously seen diagnostic",
                                 baseline=study["baseline"][key], source=study["source"], **summary))
    return pd.DataFrame(rows)


def perturbation(q, n=1000):
    """A controlled interruption and restart to separate release and residence lags."""
    pop = vpop.build_population(n, q, 3.2, .7, np.random.default_rng(54011))
    hold = np.repeat([20., 0., 17.5], [28, 14, 70])
    days = list(range(1, 113))
    initial = [("continued", np.full(112, 20.), q),
               ("hold_restart", hold, q),
               ("hold_no_restart", np.where(np.arange(112) < 28, 20., 0.), q),
               ("escalation", np.where(np.arange(112) < 28, 20., 25.), q),
               ("delayed_release", hold, {**q, "ery.release_delay_days": 3.}),
               ("variable_residence", hold, {**q, "ery.residence_elasticity": 1.})]
    rows = []
    for variant, history, p in initial:
        r = replay(pop, p, history, days, baseline_dose=20.)
        for d, values in r.items():
            rows.append(dict(variant=variant, day=d, dose=history[d-1],
                             **{k: float(np.median(values[k])) for k in LABS}))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    p = model()
    current = new_checks(p)
    current.to_csv(OUT / "public_comparisons.csv", index=False)
    former = former_checks(p)
    former.to_csv(OUT / "development_checks.csv", index=False)
    fit = former[(former.model == "reference") & (former.role == "development target")]
    if len(fit) != 4 or fit.error.abs().max() > .001:
        raise ValueError("Full simulator does not reproduce the fitting objective")
    perturbation(p).to_csv(OUT / "hold_restart.csv", index=False)
    print(current[current.model == "reference"][["group", "day", "marker", "observed", "predicted", "status"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
