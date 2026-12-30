"""Run the locked publication simulation, with safe restart of completed blocks."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
import time

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd

from run_project import one_draw
from src import scenarios
from src.publication_model import FIT, ROOT, model, previous

BASE = ROOT / "publication"
POST = ROOT / "revised" / "mcmc_posterior_draws.csv"
SEEDS = (31000000, 41000000)
SOURCE = [
    "run_publication.py", "run_project.py", "publication/ANALYSIS_PLAN.md",
    "publication/EVALUATION_PLAN.md", "implementation/hu_fit.json",
    "publication/inputs/adult_fit.json", "revised/mcmc_posterior_draws.csv",
    *["src/" + s + ".py" for s in ("simulate", "exposure", "dynamic_exposure", "voc_observation",
      "msh_policy", "erythroid", "endpoints", "priors", "params", "vpop", "scenarios", "derive",
      "adult_hu", "publication_model")]
]


def hashes():
    return {k: sha256((ROOT / k).read_bytes()).hexdigest() for k in SOURCE}


def sensitivity(q):
    def amplitude(x):
        return {"ery.hu_induction": x * q["ery.hu_induction"],
                "paule.mcv_beta": x * q["paule.mcv_beta"], "ery.supp_hu": q["ery.supp_hu"] ** x}
    old = previous()
    return {
        **{s: {} for s in ("no_effect", "biomarker_only", "pain_only", "vascular")},
        "strong_care": {"ev.pain_effect": .70},
        "no_membrane": {"mem.emax": 0.},
        "strong_membrane": {"mem.emax": .95, "mem.ec50": .5},
        "marrow_none": scenarios.STRESS["marrow"]["no imatinib suppression"],
        "marrow_double": scenarios.STRESS["marrow"]["double imatinib slope"],
        "visit_variation": {"cbc.extra_cv": .15},
        "old_model": {"ery.cell_release": False, "paule.mcv_beta": old["paule.mcv_beta"],
                      "paule.mcv_gamma": old["paule.mcv_gamma"]},
        "old_mcv": {key: old[key] for key in ("paule.mcv_beta", "paule.mcv_gamma")},
        "delayed_release": {"ery.release_delay_days": 3.},
        "variable_residence": {"ery.residence_elasticity": 1.},
        "low_hu_response": amplitude(.8), "high_hu_response": amplitude(1.2),
        "once_daily": {}, "pm_independent": {"im.am_pm_correlation": 0.},
        "pm_identical": {"im.am_pm_correlation": 1.},
        "nonlinear_binding": {"im_bind_model": "haouala"}
    }


def run_pair(name, override, group, index, n, posterior, q, inner=0, audit_path=None):
    seed = SEEDS[group] + index
    alternative = "schedule_test" if name == "once_daily" else "primary_addon"
    arms = {k: scenarios.ARMS[k] for k in ("control", alternative)}
    mechanism = name if name in scenarios.SCENARIOS else "combined"
    conditions = {"ev.pain_effect": .70} if name == "strong_care" else None
    results = one_draw({"wt": np.empty(n)}, {**q, "cbc.seed": seed}, index, seed, 52,
                       stress=override, scen_subset=[mechanism], arms_dict=arms, posterior=posterior,
                       inner_replica=inner, scenario_parameters=conditions, record_counts=True,
                       audit_path=audit_path)
    ctrl, add = results
    for row in results:
        row.update(batch=group+1, variant=name, replica=inner, patients=n)
        if (row["event_count"] + row["home_count"] != row["latent_count"]
                or row["event_count"] < row["acs_count"]):
            raise ArithmeticError("Invalid episode partition")
        keys = ["person_years", "rate_ratio", "signal_risk", "excess_signal_pp", "vascular_rate"]
        if not np.isfinite([row[k] for k in keys]).all() or not 0 <= row["signal_risk"] <= 100:
            raise ArithmeticError("Invalid endpoint")
    if (ctrl["safety_n"], ctrl["person_years"]) != (add["safety_n"], add["person_years"]):
        raise ArithmeticError("Arm denominators diverged")
    if mechanism in ("pain_only", "biomarker_only"):
        if any(ctrl[k] != add[k] for k in ("latent_count", "acs_count")):
            raise ArithmeticError("Observation changed latent episodes")
    return results


def primary_task(group, i, n, posterior, q, folder):
    audit = folder / f"incidence_batch{group+1}.csv" if i == 0 else None
    return run_pair("reference", {}, group, i, n, posterior, q, audit_path=audit)


def alternative_task(group, i, n, posterior, q):
    rows = []
    for j in range(1, 4):
        rows.extend(run_pair("reference", {}, group, i, n, posterior, q, inner=j))
    for label, override in sensitivity(q).items():
        rows.extend(run_pair(label, override, group, i, n, posterior, q))
    if i < 10:
        rows.extend(run_pair("fine_grid", {"des.dt": q["des.dt"]/2., "im.step_h": .5},
                             group, i, n, posterior, q))
    return rows


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def run(folder, jobs=6, mode="main"):
    start = time.monotonic()
    if mode == "smoke" and folder.resolve() == (BASE / "results").resolve():
        raise ValueError("Choose a separate output directory for the smoke test")
    folder.mkdir(exist_ok=True, parents=True)
    blocks = folder / "blocks"
    blocks.mkdir(exist_ok=True)
    q = model()
    posterior = read(POST)[["lam_ref", "frailty_shape", "dropout"]].to_numpy()
    n, reps, subset = (160, 2, 1) if mode == "smoke" else (2000, 1200, 100)
    manifest = dict(python=sys.version, platform=platform.system(), hashes=hashes(), n=n,
                    primary_per_seed=reps, matched_per_seed=subset, seeds=list(SEEDS),
                    options=sensitivity(q), model=q)
    lock = folder / "lock.json"
    if lock.exists() and json.loads(lock.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Run lock differs. Use a separate output folder for a changed analysis.")
    if not lock.exists():
        lock.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    stages = [("primary", primary_task, 0, reps, 40), ("sensitivity", alternative_task, 0, subset, 5)]
    if mode == "extend":
        stages.append(("extension", primary_task, reps, 2*reps, 40))
    with parallel_config(backend="loky", inner_max_num_threads=1):
        with Parallel(n_jobs=jobs) as pool:
            for label, fn, lo, hi, size in stages:
                paths = []
                for first in range(lo, hi, size):
                    end = min(first+size, hi)
                    file = blocks / f"{label}_{first:04d}.csv"
                    paths.append(file)
                    if file.exists():
                        continue
                    if hashes() != manifest["hashes"]:
                        raise ValueError("Inputs changed during the run")
                    tasks = [delayed(fn)(group, i, n, posterior, q, *([folder] if fn is primary_task else []))
                             for i in range(first, end) for group in range(2)]
                    result = pool(tasks)
                    data = pd.DataFrame(r for pair in result for r in pair)
                    tmp = file.with_suffix(".part")
                    data.to_csv(tmp, index=False)
                    tmp.replace(file)
                    print(f"{label}: {end}/{hi} indices in each independent batch, "
                          f"{time.monotonic()-start:.0f}s elapsed", flush=True)
                all_rows = pd.concat([read(x) for x in paths], ignore_index=True)
                expected = 4 * ((hi - lo) if fn is primary_task else
                                subset * (3 + len(sensitivity(q))) + min(subset, 10))
                if len(all_rows) != expected or all_rows.duplicated(
                        ["batch", "draw", "variant", "replica", "arm"]).any():
                    raise ValueError("Incorrect number of paired records")
                if hashes() != manifest["hashes"]:
                    raise ValueError("Source or inputs changed")
                all_rows.to_csv(folder / f"{label}.csv", index=False)
                print(f"{label} complete, saved {len(all_rows)} arm records", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BASE / "results")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--mode", choices=("main", "extend", "smoke"), default="main")
    args = parser.parse_args()
    run(args.out, args.jobs, args.mode)
