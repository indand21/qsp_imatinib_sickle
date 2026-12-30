"""Post-lock sensitivity to baseline in-person care. Uses only published aggregates.

For the fixed-episode contrast rescale the forward parameter *after* generating
the same prior counts and cohort. The frozen model and prior-year screen stay
intact. For the nominal contrast its ordinary p_care parameter changes alone.
"""
import argparse
import json
from pathlib import Path

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd

from mechanism_diagnostics import observation_bounds
from run_project import one_draw
from run_publication import BASE, POST, SEEDS, hashes, read
from src import priors, scenarios, vpop
from src.publication_model import model
from src.publication_stats import PARAMETERS, paired, matches

STUDY = BASE / "inputs" / "elipsis.csv"
RESULTS = BASE / "results"
OUT = BASE / "evaluation"
CASES = ("fixed_episodes", "fixed_nominal")
KEY = ["batch", "draw"]
KEEP = ["event_count", "latent_count", "home_count", "acs_count",
        "rate", "vascular_rate", "home_episode_rate", "attended_episode_share",
        "signal_risk", "person_years", "home_pain_days_py"]
METRICS = ["control_rate", "rate", "control_vascular_rate", "vascular_rate", "rate_ratio",
           "vascular_rr", "control_attended_episode_share", "attended_episode_share",
           "control_home_episode_rate", "home_episode_rate", "delta_home_pain_days",
           "excess_signal_pp"]


def study_fraction(path=STUDY):
    row = read(path)
    if len(row) != 1 or row.source_key.item() != "A12":
        raise ValueError("Expected a single ELIPSIS aggregate")
    r = row.iloc[0]
    total = r.events_in_person_pct + r.events_indirect_pct + r.events_home_only_pct
    if (not np.isclose(total, 100.) or not np.isclose(
            r.events_in_person_pct, r.events_direct_pct + r.events_hospital_pct)
            or not 0 < r.events_in_person_pct < 100 or not r.voc_days >= r.voc_events > 0):
        raise ValueError("Inconsistent ELIPSIS event categories or denominators")
    return float(r.events_in_person_pct) / 100.


def implied_attendance(recorded, relative_capture):
    """v = P(report | no in-person contact) / P(report | in-person)."""
    if not 0 < recorded < 1 or not 0 < relative_capture < np.inf:
        raise ValueError("Invalid observed proportion or relative capture")
    return recorded * relative_capture / (1 - recorded + recorded * relative_capture)


def reporting_limits(q, recorded):
    tables = []
    baseline = q["ev.p_care"]
    ratio_to_baseline = baseline * (1 - recorded) / ((1 - baseline) * recorded)
    for v in [.5, 1., 2., ratio_to_baseline]:
        p = implied_attendance(recorded, v)
        t = observation_bounds({**q, "ev.p_care": p})
        t = t[t.max_log_odds_shift.isin([.35, .7])].copy()
        t.insert(0, "relative_capture", v)
        t.insert(0, "reported_in_person", recorded)
        tables.append(t)
    return pd.concat(tables, ignore_index=True)


def options(case, q, p):
    p0, a0 = q["ev.p_care"], q["ev.p_acs"] * q["ev.p_care"]
    if not 0 < p < 1 or not 0 <= a0 < p0 < 1 or case not in CASES:
        raise ValueError("Invalid probability or scenario")
    if case == "fixed_episodes":
        if p <= a0 or q["des.inf_drop_voc"] != 0:
            raise ValueError("Cannot preserve ACS probability or withdrawal")
        return p / p0, {"ev.p_care": p, "ev.p_acs": a0 / p}
    return 1., {"ev.p_care": p}


def simulate_pair(batch, draw, q, posterior, p, n, case, weeks=52):
    seed = SEEDS[batch-1] + draw
    rng = np.random.default_rng([seed, 818])
    lam, shape, dropout = posterior[rng.integers(len(posterior))]
    base = {**q, "des.dropout": float(dropout), "cbc.seed": seed}
    individual = {**base, **priors.draw(np.random.default_rng(seed))}
    pop = vpop.build_population(n, individual, lam, shape, rng)
    factor, changes = options(case, q, p)
    pop["lam_ref"] *= factor
    arms = {k: scenarios.ARMS[k] for k in ("control", "primary_addon")}
    rows = one_draw(pop, base, draw, seed, weeks, stress=changes, scen_subset=["combined"],
                    arms_dict=arms, record_counts=True)
    for r in rows:
        r.update(batch=batch, replica=0, variant=case, patients=n, frailty_shape=shape,
                 screen_lam=lam, care_baseline=p, per_episode_acs=changes.get(
                     "ev.p_acs", q["ev.p_acs"]) * p)
    return rows


def prepare(arms, reference, q, p):
    """Check each arm against exactly the reference rows for the same seed."""
    idx = KEY + ["arm"]
    ref = reference.set_index(idx).sort_index()
    std = reference.assign(screen_lam=reference.lam_ref, care_baseline=q["ev.p_care"],
                           per_episode_acs=q["ev.p_care"] * q["ev.p_acs"])
    if len(arms) != len(CASES) * len(reference) or set(arms.variant) != set(CASES):
        raise ValueError("Incomplete matched set")
    for case in CASES:
        subset = arms[arms.variant == case].set_index(idx).sort_index()
        pd.testing.assert_index_equal(ref.index, subset.index)
        factor, changes = options(case, q, p)
        for col in [*PARAMETERS, "safety_n", "patients", "completed_n", "deaths_pct", "signal_risk",
                    "person_years", "hb", "retic", "mcv", "anc", "plt", "care_coefficient"]:
            matches(subset["screen_lam" if col == "lam_ref" else col], ref[col], "replay " + col)
        matches(subset.lam_ref, ref.lam_ref * factor, "forward intensity")
        matches(subset.care_baseline, p, "baseline attendance")
        matches(subset.per_episode_acs, p * changes.get("ev.p_acs", q["ev.p_acs"]), "ACS probability")
        if case == "fixed_episodes":
            for col in ["latent_count", "acs_count"]:
                matches(subset[col], ref[col], "unchanged " + col)
    raw = pd.concat([std, arms], ignore_index=True)
    raw_pairs = paired(raw)
    fields = ["variant", *KEY]
    extra = [k for k in KEEP if "control_" + k not in raw_pairs]
    control = raw.loc[raw.arm == "control", fields + extra].rename(
        columns={k: "control_" + k for k in extra})
    merged = raw_pairs.merge(control, on=fields, how="inner", validate="1:1")
    keydata = ["simulation_seed", "patients", "beta_S", "screen_lam", "lam_ref",
               "care_baseline", "per_episode_acs"]
    measures = ["rate_ratio", "vascular_rr", "delta_home_pain_days", "excess_signal_pp",
                "benefit", "risk", "joint"]
    return merged[fields + keydata + ["control_" + k for k in KEEP] + KEEP + measures]


def summarize(rows):
    """Recompute ratios and labels independently from paired counts before reporting."""
    if set(rows.variant) != {"reference", *CASES} or rows.duplicated([*KEY, "variant"]).any():
        raise ValueError("Missing scenario or duplicate diagnostic row")
    for arm in ("control_", ""):
        def x(col):
            return rows[arm + col]
        if (x("acs_count") > x("event_count")).any() or (x("home_count") < 0).any():
            raise ValueError("Inconsistent ACS or home counts")
        matches(x("latent_count"), x("event_count") + x("home_count"), "episode partition")
        matches(x("attended_episode_share"), x("event_count") / x("latent_count"), "care share")
        for rate, n in [("rate", "event"), ("vascular_rate", "latent"), ("home_episode_rate", "home")]:
            matches(x(rate), x(n + "_count") / x("person_years"), rate)
    matches(rows.person_years, rows.control_person_years, "paired follow-up")
    matches(rows.rate_ratio, rows.rate / rows.control_rate, "attended ratio")
    matches(rows.vascular_rr, rows.vascular_rate / rows.control_vascular_rate, "underlying ratio")
    matches(rows.excess_signal_pp, rows.signal_risk - rows.control_signal_risk, "excess")
    matches(rows.delta_home_pain_days, rows.home_pain_days_py - rows.control_home_pain_days_py, "home days")
    if not (rows.benefit.eq(rows.rate_ratio <= .75) & rows.risk.eq(rows.excess_signal_pp <= 5)
            & rows.joint.eq(rows.benefit & rows.risk)).all():
        raise ValueError("Inconsistent threshold labels")
    base = rows[rows.variant == "reference"].set_index(KEY).sort_index()
    summaries, shifts = [], []
    for variant in ("reference", *CASES):
        case = rows[rows.variant == variant].set_index(KEY).sort_index()
        pd.testing.assert_index_equal(case.index, base.index)
        for k in ("simulation_seed", "screen_lam", "beta_S", "excess_signal_pp", "person_years"):
            matches(case[k], base[k], k)
        if variant == "fixed_episodes":
            for k in ("latent_count", "acs_count", "control_latent_count", "control_acs_count"):
                matches(case[k], base[k], k)
        for sign, block in (("all", case), ("nonnegative", case[case.beta_S >= 0])):
            if block.empty:
                continue
            ref = base.loc[block.index]
            discordant = (block.rate_ratio < 1.) & (block.vascular_rr >= 1.)
            summaries.append(dict(
                variant=variant, slope=sign, draws=len(block), probability=block.care_baseline.iloc[0],
                attended_hits=int(block.benefit.sum()), joint_hits=int(block.joint.sum()),
                discordant=int(discordant.sum()),
                attended_only_hits=int((block.benefit & (block.vascular_rr > .75)).sum()),
                joint_gains=int((block.joint & ~ref.joint).sum()),
                joint_losses=int((~block.joint & ref.joint).sum()),
                **{k: block[k].median() for k in METRICS}))
            if variant != "reference":
                for k in METRICS:
                    delta = block[k] - ref[k]
                    low, mid, high = np.quantile(delta, [.025, .5, .975])
                    shifts.append(dict(variant=variant, slope=sign, draws=len(block), endpoint=k,
                                       draw_p025=low, median_change=mid, draw_p975=high))
    return pd.DataFrame(summaries), pd.DataFrame(shifts)


def main(out=OUT, jobs=2):
    q = model()
    lock = json.loads((RESULTS / "lock.json").read_text(encoding="utf-8"))
    if (hashes() != lock["hashes"] or lock["model"] != q or lock["seeds"] != list(SEEDS)
            or lock["n"] != 2000 or lock["matched_per_seed"] != 100):
        raise ValueError("Need the original primary run")
    p = study_fraction()
    post = read(POST)[["lam_ref", "frailty_shape", "dropout"]].to_numpy()
    reference = read(RESULTS / "primary.csv")
    ref = reference[reference.draw < lock["matched_per_seed"]].copy()
    if len(ref) != 400 or set(ref.variant) != {"reference"} or not ref.replica.eq(0).all():
        raise ValueError("Incomplete or incompatible reference cohort")
    with parallel_config(backend="loky", inner_max_num_threads=1):
        pairs = Parallel(n_jobs=jobs, verbose=5)(
            delayed(simulate_pair)(b, i, q, post, p, lock["n"], case)
            for i in range(lock["matched_per_seed"]) for b in (1, 2) for case in CASES)
    data = prepare(pd.DataFrame([r for pair in pairs for r in pair]), ref, q, p)
    summary, shifts = summarize(data)
    out.mkdir(exist_ok=True, parents=True)
    for suffix, frame in [("pairs", data), ("summary", summary), ("shifts", shifts),
                          ("reporting", reporting_limits(q, p))]:
        frame.to_csv(out / ("attendance_" + suffix + ".csv"), index=False)
    print(summary[["variant", "slope", "draws", "control_rate", "control_vascular_rate",
                   "rate_ratio", "joint_hits"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    main(args.out, args.jobs)
