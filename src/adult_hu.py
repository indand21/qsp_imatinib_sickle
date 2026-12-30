"""Adult HU calibration and cohort comparisons using published medians."""
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from . import simulate, vpop


# Baseline medians initialize synthetic cohorts. No patient-level data are
# inferred from these records. Missing markers use VPop assumptions.
PAULE = "https://pmc.ncbi.nlm.nih.gov/articles/PMC3118100/#T3"
HEBERT = "https://onlinelibrary.wiley.com/doi/full/10.1002/ajh.25937#ajh25937-tbl-0001"
TAYO = "https://pmc.ncbi.nlm.nih.gov/articles/PMC6235722/#T1"

COHORTS = {
    "Paule Table 3": dict(
        source=PAULE, weeks=26, dose=20., fixed=False,
        baseline={"hbf": 6.3, "hb": 8.8, "mcv": 90., "plt": 428.},
        targets=[(26, "hbf", 15.7, 46), (26, "hb", 9.6, 55),
                 (26, "mcv", 111., 55), (26, "plt", 316., 55)],
    ),
    "Hebert Table 1 group B": dict(
        source=HEBERT, weeks=26, dose=15., fixed=False,
        baseline={"hbf": 6.2, "hb": 8.4, "mcv": 89.5, "retic": 245.5, "plt": 432.5},
        targets=[(26, "hbf", 14.2, 12), (26, "hb", 9.5, 11),
                 (26, "mcv", 100.5, 12), (26, "retic", 120., 10), (26, "plt", 354.5, 12)],
    ),
    "Tayo Table 1": dict(
        source=TAYO, weeks=52, dose=500., fixed=True, stop_after=168,
        baseline={"hbf": 4., "hb": 7.8, "mcv": 87.1, "anc": 5.3, "plt": 467.},
        targets=[(12, "hb", 8.1, 48), (12, "mcv", 94.5, 48), (12, "anc", 4.1, 47),
                 (12, "plt", 382., 48), (24, "hb", 8.3, 44), (24, "mcv", 95.5, 44),
                 (24, "anc", 4.4, 44), (24, "plt", 411., 44),
                 (28, "hb", 8.0, 38), (28, "mcv", 94.2, 37),
                 (28, "anc", 4.4, 37), (28, "plt", 386., 38),
                 (40, "hb", 8.2, 27), (40, "mcv", 91.9, 27),
                 (40, "anc", 5.2, 27), (40, "plt", 394., 27),
                 (52, "hb", 7.6, 26), (52, "mcv", 91.7, 25),
                 (52, "anc", 4.7, 26), (52, "plt", 401., 25)],
    ),
}

FITTED = ["ery.hu_induction", "paule.mcv_beta", "ery.supp_hu"]
LAB_UNITS = {"hbf": "%", "hb": "g/dL", "mcv": "fL", "retic": "10^9/L",
             "anc": "10^9/L", "plt": "10^9/L"}


def make_adult_cohort(name, p, n, seed):
    study = COHORTS[name]
    overrides = {}
    for key, median in study["baseline"].items():
        kind, _, spread, lower, upper = vpop.MARGINALS[key]
        overrides[key] = (kind, median, spread, lower, upper)
    if name == "Tayo Table 1":
        overrides["wt"] = ("lognorm", 500. / 9.6, .12, 38., 100.)
    return vpop.build_population(n, p, 3., .8, np.random.default_rng(seed),
                                 min_prior_voc=0, marginal_overrides=overrides)


def evaluate_cohort(name, p, pop, streams, *, apply_holds=False, cohort_replicates=0):
    """Evaluate adult HU initiation at each tabulated visit."""
    study = COHORTS[name]
    q = {**p, "des.dropout": 0.0, "hu_pk_model": "paule"}
    q["des.adherence"] = 1.0
    b0 = simulate.baseline(pop, q, 0.)
    dose = study["dose"] if study["fixed"] else np.clip(study["dose"] * pop["wt"], 500., 2000.)
    b = simulate.initiate_hu(pop, q, b0, dose)
    if "ery.hu_induction" not in q:
        # Saturating induction around 3× the baseline production fraction
        # provides a transparent starting point for the adult fit.
        b["fmax_i"] = 2. * b0["init"]["F"]
    tab = simulate.exposure_tables(pop, q, 0., 24.)
    rows = []
    rng = np.random.default_rng(7284)
    for w in sorted({entry[0] for entry in study["targets"]}):
        res = simulate.simulate_arm(pop, q, b, tab, streams, weeks=w, apply_holds=apply_holds,
                                    stop_hu_after_days=study.get("stop_after"))
        for _, marker, observed, observed_n in (entry for entry in study["targets"] if entry[0] == w):
            values = res[marker]
            baseline = float(np.median(pop[marker]))
            estimate = float(np.median(values))
            row = dict(
                cohort=name, week=w, marker=marker, unit=LAB_UNITS[marker],
                target_baseline=study["baseline"][marker], simulated_baseline=baseline,
                observed_median=observed, observed_n=observed_n, simulated_median=estimate,
                simulated_q1=float(np.percentile(values, 25)), simulated_q3=float(np.percentile(values, 75)),
                error=estimate-observed, source=study["source"], holds=apply_holds,
                phase="off HU" if w * 7 > study.get("stop_after", study["weeks"] * 7) else "on HU",
            )
            if cohort_replicates:
                medians = np.median(rng.choice(values, size=(cohort_replicates, observed_n)), axis=1)
                lower, upper = np.quantile(medians, [.05, .95])
                row.update(cohort_median_p05=lower, cohort_median_p95=upper,
                           inside_90pct=bool(lower <= observed <= upper),
                           cohort_replicates=cohort_replicates)
            rows.append(row)
    return pd.DataFrame(rows)


def calibrate_adult_hu(p, n=600, seed=4201):
    """Fit three response amplitudes to Paule six-month aggregates.

    Relative weights are 1 per 1 percentage point HbF, 0.5 g/dL Hb and
    3 fL MCV. These are fitting scales, without a sampling likelihood.
    """
    name = "Paule Table 3"
    population = make_adult_cohort(name, p, n, seed)
    streams = simulate.make_streams(n, 182, np.random.default_rng(seed + 1))
    initial = np.array([2., p["paule.mcv_beta"], p["ery.supp_hu"]])
    lo, hi = np.array([0., .01, .5]), np.array([12., .35, 1.])
    scales = {"hbf": 1., "hb": .5, "mcv": 3.}
    before = evaluate_cohort(name, {**p, **dict(zip(FITTED, initial))}, population, streams)

    def residual(x):
        rows = evaluate_cohort(name, {**p, **dict(zip(FITTED, x))}, population, streams)
        selected = rows[rows.marker.isin(scales)]
        return selected.error / selected.marker.map(scales)

    fitted = least_squares(residual, initial, bounds=(lo, hi), max_nfev=35)
    values = dict(zip(FITTED, map(float, fitted.x)))
    after = evaluate_cohort(name, {**p, **values}, population, streams)
    table = before.merge(after, on=["cohort", "week", "marker", "unit", "source"], suffixes=("_before", "_after"))
    table["role"] = np.where(table.marker.isin(scales), "fit target", "same-source platelet comparison")
    return values, table, dict(
        population=n, seed=seed, optimizer_success=bool(fitted.success),
        optimizer_evaluations=int(fitted.nfev), residual_scales=scales,
        bounds={key: [float(l), float(h)] for key, l, h in zip(FITTED, lo, hi)},
        at_bound={key: bool(np.isclose(x, l, atol=.002) or np.isclose(x, h, atol=.002))
                  for key, x, l, h in zip(FITTED, fitted.x, lo, hi)},
    )
