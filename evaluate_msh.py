"""Trial-specific, aggregate-only replay of the randomized MSH period."""
import json
import numpy as np
import pandas as pd

from src import endpoints, simulate, vpop
from src.publication_model import ROOT, model, previous
from evaluate_public import OUT, anchor

# Approximate pooled starting values, using randomized sample sizes (Table 1).
LABS = dict(hb=(8.4, 8.5), mcv=(94., 93.), hbf=(5., 5.2), plt=(468., 457.), retic=(327., 325.))
HISTORY = np.array([[.44, .26, .30], [.44, .21, .35]])
ARM_N = np.array([152, 147])
OBS = {
    "hu": dict(rate=2.5, first_month=3., second_month=8.8, acs_pct=100*25/152,
               max_dose_pct=21., hospitalization_rate=1.),
    "placebo": dict(rate=4.5, first_month=1.5, second_month=4.6, acs_pct=100*51/147,
                    hospitalization_rate=2.4),
}
SEED = 260032
WEEKS = 91


def pooled(v):
    return np.average(v, axis=0, weights=ARM_N)


def match_msh(p, n):
    """Preserve the previous rate transfer and condition on trial baseline summaries."""
    cal = json.loads((ROOT / "revised" / "run_metadata.json").read_text(encoding="utf-8"))["calibration"]
    ds = p["inj.s_base"] * p["inj.hbf_prot"] * (.095-.051) / (p["ery.hbf_high"]-p["ery.hbf_low"])
    lam = cal["lam_ref"] * np.exp(p["ev.beta_S"] * ds / .095 * .5)
    overrides = {"age": ("norm", 30., 8.5, 18., 58.), "anc": ("lognorm", 6.8, .35, 2.2, 18.)}
    limits = dict(hb=(5.8, 12.), mcv=(60., 120.), hbf=(2.28, 28.6), plt=(110., 1200.), retic=(45., 900.))
    for lab, val in LABS.items():
        kind, _, spread, *_ = vpop.MARGINALS[lab]
        overrides[lab] = (kind, pooled(val), spread, *limits[lab])
    rng = np.random.default_rng(SEED)
    source = vpop.build_population(n*6, p, lam, cal["frailty_shape"], rng, min_prior_voc=3,
                                    hbss_only=True, marginal_overrides=overrides)
    counts = np.digitize(source["prior_voc"], [6, 10])
    sizes = np.round(n * pooled(HISTORY)).astype(int)
    sizes[-1] = n - sum(sizes[:2])
    sel = rng.permutation(np.concatenate([rng.choice(np.flatnonzero(counts == i), k, replace=False)
                                          for i, k in enumerate(sizes)]))
    pop = {k: v[sel] for k, v in source.items()}
    for lab, val in LABS.items():
        pop[lab] = anchor(pop[lab], pooled(val), True, *limits[lab])
    return pop


def km_median(event, end):
    """KM time when first or second crisis crosses 50%, death censored as in historical replay."""
    r = dict(day=event, obs_days=end, deaths=np.zeros(len(event), bool))
    return endpoints.first_event(r, "day")[1] / 30.4375


def metrics(r, ids, hu):
    d = r["obs_days"][ids]
    def rate(key):
        return np.median(365. * r[key][ids] / d)
    out = dict(rate=rate("events"), first_month=km_median(r["first_voc_day"][ids], d),
               second_month=km_median(r["second_voc_day"][ids], d),
               acs_pct=100.*np.mean(r["acs_events"][ids] > 0), hospitalization_rate=rate("admissions"))
    if hu:
        final = r["final_hu_mgkg"][ids]
        complete = r["completed"][ids]
        out.update(max_dose_pct=100.*np.mean(final[complete] >= 35.-1e-8) if complete.any() else np.nan)
    return out


def simulate_trial(pop, q, *, scale_floors=(.12, .045), weeks=WEEKS, streams=None,
                   capture_days=()):
    n = len(pop["wt"])
    b0 = simulate.baseline(pop, q, 0.)
    treated = simulate.initiate_hu(pop, q, b0, 15.*pop["wt"])
    s, _ = simulate.susceptibility(b0, b0["init"]["R_low"], b0["init"]["R_high"])
    d = sum(b0["init"]["D_"+k]*b0["init"]["R_"+k] for k in ("low", "high")) / pop["hb"]
    stats = dict(s_mean=s, s_sd=max(scale_floors[0], float(s.std())),
                 d_mean=d, d_sd=max(scale_floors[1], float(d.std())))
    if streams is None:
        streams = simulate.make_streams(n, weeks*7, np.random.default_rng(SEED+1), extended=True)
    tab = simulate.exposure_tables(pop, q, 0., 24.)
    # Simulate both counterfactual trajectories. For resampling trial arms, draw
    # independently with the actual allocation sizes (no paired observed data).
    hu = simulate.simulate_arm(pop, {**q, "hu_protocol": "msh"}, treated, tab, streams,
                               weeks=weeks, baseline_stats=stats, capture_days=capture_days)
    pbo = simulate.simulate_arm(pop, {**q, "monitoring": "biweekly"}, b0, tab, streams,
                                weeks=weeks, baseline_stats=stats, apply_holds=False, capture_days=capture_days)
    return hu, pbo


def criterion(endpoint, estimate, target):
    if not np.isfinite(estimate):
        return np.nan, "unevaluable"
    if endpoint == "hospitalization_rate":
        return np.nan, "descriptive"
    tol = 10. if endpoint.endswith("_pct") else .25 * target
    return tol, "compatible" if abs(estimate-target) <= tol else "discrepancy"


def run_trial(pop, q, label, nsim=2000):
    n = len(pop["wt"])
    hu, pbo = simulate_trial(pop, q)
    table, draws = [], {}
    rng = np.random.default_rng(9981)
    for name, result, size in zip(("hu", "placebo"), (hu, pbo), ARM_N):
        point = metrics(result, np.arange(n), name == "hu")
        draws[name] = pd.DataFrame([metrics(result, rng.integers(0, n, size), name == "hu")
                                    for _ in range(nsim)])
        for key, target in OBS[name].items():
            tol, status = criterion(key, point[key], target)
            y = draws[name][key]
            # Missing KM medians denote follow-up with <50% affected.
            ranks = np.sort(y.fillna(np.inf).to_numpy())
            lo, hi = ranks[np.round(np.array([.05,.95]) * (nsim-1)).astype(int)]
            table.append(dict(model=label, arm=name, endpoint=key, observed=target, predicted=point[key],
                              error=point[key]-target, tolerance=tol, status=status, nominal_n=size,
                              simulation_p05=lo, simulation_p95=hi, unreached_replicates=int(y.isna().sum())))
    rate_hu, rate_control = [next(r["predicted"] for r in table if r["arm"] == arm and r["endpoint"] == "rate")
                             for arm in ("hu", "placebo")]
    ratio = rate_hu/rate_control
    target = OBS["hu"]["rate"]/OBS["placebo"]["rate"]
    tol, status = criterion("median_rate_ratio", ratio, target)
    lo, hi = (draws["hu"].rate/draws["placebo"].rate).quantile([.05,.95])
    table.append(dict(model=label, arm="contrast", endpoint="median_rate_ratio", observed=target,
                      predicted=ratio, tolerance=tol, status=status, simulation_p05=lo, simulation_p95=hi,
                      error=ratio-target, nominal_n=299, unreached_replicates=0))
    table.append(dict(model=label, arm="hu", endpoint="ARC_recovery_after_hold", observed=np.nan,
                      predicted=np.nan, status="unevaluable"))
    holds = hu["n_holds"] > 0
    rec = hu["recovery_days"]
    detail = dict(model=label, n=n, mean_observed_months=hu["obs_days"].mean()/30.4375,
                  prior_3_5_pct=100*np.mean(pop["prior_voc"]<=5), prior_10plus_pct=100*np.mean(pop["prior_voc"]>=10),
                  observed_at_end=int(hu["completed"].sum()), any_interruption_pct=100.*holds.mean(),
                  terminal_dose_35_pct_all_last_known=100.*np.mean(hu["final_hu_mgkg"] >= 35.-1e-8),
                  mean_delivered_mgkg_day=hu["mean_delivered_hu_mgkg"].mean(),
                  recovered_within_14d_among_holds_pct=100*np.mean((rec[holds] >= 0) & (rec[holds] <= 14)),
                  recovery_unobserved_n=int(np.sum(holds & (rec < 0))),
                  mean_rate_ratio=(hu["events"].sum()/hu["obs_days"].sum()) /
                                  (pbo["events"].sum()/pbo["obs_days"].sum()),
                  ordering=rate_hu<rate_control)
    return table, detail


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    p = model()
    pop = match_msh(p, 4000)
    settings = {"prior_matched": previous(), "reference": p,
                "visit_variation": {**p, "cbc.extra_cv": .15, "cbc.seed": 7192},
                "complete_follow_up": {**p, "des.dropout": 0.},
                "variable_residence": {**p, "ery.residence_elasticity": 1.}}
    records, checks = [], []
    for key, q in settings.items():
        if key != "complete_follow_up":
            q = {**q, "des.dropout": .12}
        table, row = run_trial(pop, q, key)
        records.extend(table)
        checks.append(row)
    df = pd.DataFrame(records)
    df.to_csv(OUT / "msh_checks.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT / "msh_process.csv", index=False)
    print(df[df.model == "reference"][["arm","endpoint","observed","predicted","status"]].round(3).to_string(index=False))
    print(pd.DataFrame(checks).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
