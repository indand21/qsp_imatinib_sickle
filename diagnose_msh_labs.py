"""Post-freeze diagnostic of early and late MSH blood counts using public means.

The early-to-late statistic subtracts two arm contrasts. Trial-sized resamples
of complete simulated trajectories retain within-person covariance. No clinical
record, change-score SD or measured time of recovery is inferred from this table.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from diagnose_msh_counts import measurement
from evaluate_msh import OUT, SEED, match_msh, model, previous, simulate_trial
from src import simulate

INPUT = OUT.parent / "inputs" / "msh_laboratory.csv"
UNITS = dict(retic="10^9/L", hb="g/dL", mcv="fL", anc="10^9/L", plt="10^9/L", hbf="%")
ARMS = ("hu", "placebo")
WEEKS = 104
EARLY = "week10"
LATE = ("week104", "week90", "last_observed")
DAYS = range(14, WEEKS*7+1, 14)
RESAMPLES = 2000


def read_targets(path=INPUT):
    data = pd.read_csv(path, float_precision="round_trip")
    keys = ["assessment", "marker"]
    expected = {(a, k) for a in ("baseline", EARLY, "late") for k in UNITS
                if (a, k) != (EARLY, "hbf")}
    if data.duplicated(keys).any() or set(map(tuple, data[keys].to_numpy())) != expected:
        raise ValueError("Need one row per reported MSH marker and assessment")
    for row in data.itertuples():
        x = np.array([row.hu_mean, row.placebo_mean, row.hu_sd, row.placebo_sd])
        if row.unit != UNITS[row.marker] or not np.isfinite(x).all() or min(x) <= 0:
            raise ValueError("Check the laboratory units or reported group summaries")
        if row.assessment == "baseline":
            if row.source_key != "A11" or not np.isnan([row.hu_n, row.placebo_n, row.mean_difference,
                                                        row.ci_low, row.ci_high]).all():
                raise ValueError("No forest plot effect for baseline")
            continue
        n = (119, 120) if (row.marker, row.assessment) == ("anc", "late") else (152, 147)
        if row.source_key != "A13" or (row.hu_n, row.placebo_n) != n:
            raise ValueError("Check MSH forest plot source and nominal sizes")
        # Reproduce each review CI directly from the printed arm summaries.
        delta = row.hu_mean - row.placebo_mean
        se = np.hypot(row.hu_sd / np.sqrt(row.hu_n), row.placebo_sd / np.sqrt(row.placebo_n))
        expected_ci = delta + norm.ppf([.025, .975]) * se
        if (not np.isclose(delta, row.mean_difference, rtol=0, atol=1e-10)
                or not np.allclose(expected_ci, [row.ci_low, row.ci_high], rtol=0, atol=.00501)):
            raise ValueError("Inconsistent printed difference or CI for " + row.marker)
    return data.set_index(keys)


def alternatives():
    q = model()
    return {"reference": q, "prior_matched": previous(),
            "variable_residence": {**q, "ery.residence_elasticity": 1.},
            "visit_variation": {**q, "cbc.extra_cv": .15},
            "double_visit_variation": {**q, "cbc.extra_cv": .30},
            "full_adherence": {**q, "des.adherence": 1.}}


def capture_arm(pop, result, streams, q):
    """One scheduled measurement per observed profile at each diagnostic visit."""
    slots = {"baseline": {k: pop[k].copy() for k in UNITS}}
    n = len(pop["hb"])
    last = {k: np.full(n, np.nan) for k in UNITS}
    date = np.zeros(n, dtype=int)
    if set(result["snapshots"]) != set(DAYS):
        raise ValueError("Incomplete scheduled visit series")
    for day in DAYS:
        snap = result["snapshots"][day]
        mask = snap["observed"]
        np.testing.assert_array_equal(mask, result["obs_days"] >= day)
        cbc = measurement(snap, streams["assay"][:, day-1], q, day)
        values = dict(zip(("anc", "plt", "hb", "retic"), cbc, strict=True))
        values.update(mcv=snap["mcv"], hbf=snap["hbf"])
        if any(not np.isfinite(x[mask]).all() or np.any(x[mask] <= 0) for x in values.values()):
            raise ValueError("Invalid simulated laboratory value")
        for k, x in values.items():
            last[k][mask] = x[mask]
        date[mask] = day
        if day in (70, 630, 728):
            slots["week"+str(day//7)] = {k: np.where(mask, x, np.nan) for k, x in values.items()}
    np.testing.assert_array_equal(date, result["obs_days"]//14*14)
    slots["last_observed"] = last
    return slots


def summary(x, n, arm, samples):
    """Resample independently for each randomized arm, never pairing across arms."""
    x = np.asarray(x, dtype=float)
    if np.isinf(x).any() or arm not in ARMS or int(n) != n or n < 2 or samples < 2:
        raise ValueError("Invalid trial-sized replication")
    x = x[np.isfinite(x)]
    if len(x) < 2:
        raise ValueError("No support for this laboratory assessment")
    rng = np.random.default_rng([833456, ARMS.index(arm)])
    means = x[rng.integers(0, len(x), (samples, int(n)))].mean(axis=1)
    return x.mean(), x.std(ddof=1), len(x), means


def level_rule(k, observed, predicted, before, simulated_before):
    tol = {"hb": 1., "anc": 1., "mcv": 5., "hbf": 3.}.get(k, .25 * observed)
    direction = "not_required"
    if k == "retic" and abs(observed - before) >= .10 * before:
        direction = ("agrees" if (observed-before) * (predicted-simulated_before) > 0
                     else "disagrees")
    status = "compatible" if abs(predicted-observed) <= tol and direction != "disagrees" else "discrepancy"
    return dict(tolerance=tol, direction=direction, status=status)


def contrast(estimates, observed):
    central = estimates["hu"][0] - estimates["placebo"][0]
    draws = estimates["hu"][3] - estimates["placebo"][3]
    low, high = np.quantile(draws, [.05, .95])
    return dict(observed=observed, predicted=central, error=central-observed,
                simulation_p05=low, simulation_p95=high)


def summarize(slots, targets, case, samples=RESAMPLES):
    """Level summaries, independent-arm differences and repeated-visit differences."""
    levels, contrasts, changes = [], [], []
    for k, unit in UNITS.items():
        base = targets.loc[("baseline", k)]
        for arm in ARMS:
            values = slots[arm]["baseline"][k]
            obs = base[arm+"_mean"]
            levels.append(dict(model=case, visit="baseline", marker=k, unit=unit, arm=arm,
                               observed=obs, predicted=values.mean(), error=values.mean()-obs,
                               observed_sd=base[arm+"_sd"], predicted_sd=values.std(ddof=1),
                               virtual_n=len(values), status="baseline_only"))
        for visit in (EARLY, *LATE):
            if k == "hbf" and visit == EARLY:
                continue
            target = targets.loc[(EARLY if visit == EARLY else "late", k)]
            common = dict(model=case, visit=visit, marker=k, unit=unit)
            estimates, diffs = {}, {}
            for arm in ARMS:
                n = int(target[arm+"_n"])
                obs = target[arm+"_mean"]
                values = slots[arm][visit][k]
                estimates[arm] = summary(values, n, arm, samples)
                center, spread, count, means = estimates[arm]
                low, high = np.quantile(means, [.05, .95])
                rule = level_rule(k, obs, center, base[arm+"_mean"], slots[arm]["baseline"][k].mean())
                levels.append(dict(**common, arm=arm, observed=obs, predicted=center, error=center-obs,
                                   observed_sd=target[arm+"_sd"], predicted_sd=spread, virtual_n=count,
                                   nominal_n=n, simulation_p05=low, simulation_p95=high, **rule))
                if visit != EARLY and k != "hbf":
                    early = targets.loc[(EARLY, k)]
                    # Subtract within each person *before* dropping missing pairs or resampling.
                    change = values - slots[arm][EARLY][k]
                    size = min(n, int(early[arm+"_n"]))
                    diffs[arm] = summary(change, size, arm, samples)
            contrasts.append(dict(**common, review_ci_low=target.ci_low, review_ci_high=target.ci_high,
                                  **contrast(estimates, target.mean_difference)))
            if diffs:
                reported = target.mean_difference - early.mean_difference
                changes.append(dict(**common, virtual_hu=diffs["hu"][2], virtual_placebo=diffs["placebo"][2],
                                    hu_change=diffs["hu"][0], placebo_change=diffs["placebo"][0],
                                    **contrast(diffs, reported)))
    return levels, contrasts, changes


def calculate(pop, pars, targets, case, samples=RESAMPLES):
    q = {**pars, "des.dropout": .12, "cbc.seed": 7192}
    streams = simulate.make_streams(len(pop["wt"]), WEEKS*7, np.random.default_rng(SEED+1), extended=True)
    outputs = simulate_trial(pop, q, weeks=WEEKS, streams=streams, capture_days=DAYS)
    slots = {arm: capture_arm(pop, outcome, streams, q)
             for arm, outcome in zip(ARMS, outputs, strict=True)}
    return summarize(slots, targets, case, samples)


def main(out=OUT):
    targets = read_targets()
    pop = match_msh(model(), 4000)
    tables = [[], [], []]
    for case, q in alternatives().items():
        for rows, block in zip(tables, calculate(pop, q, targets, case), strict=True):
            rows.extend(block)
        print("Completed", case, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    for label, records in zip(["levels", "contrasts", "trajectory"], tables, strict=True):
        frame = pd.DataFrame(records)
        frame.to_csv(out / ("msh_lab_"+label+".csv"), index=False)
        print(frame[(frame.marker=="retic") & ((frame.model=="reference") |
               (frame.visit=="week104"))].round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    main(parser.parse_args().out)
