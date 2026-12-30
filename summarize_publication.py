"""Apply the locked precision rule, summarize matched effects and audit coverage."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from run_publication import BASE, read, hashes, sensitivity
from src.publication_stats import (distribution, precision, threshold_grid, nested_error,
                                   changes, paired, ID, PRIMARY, MEASURES)


def requirements(truth, message):
    if not truth:
        raise ValueError(message)


def batch_precision(g):
    return pd.DataFrame([dict(batch=name,**precision(frame,77182+i))
                         for i,(name,frame) in enumerate([("pooled",g),("1",g[g.batch==1]),("2",g[g.batch==2])])])


def check_rows(g, lock, start, size):
    for i,seed in enumerate(lock["seeds"],1):
        b = g[g.batch==i]
        requirements(sorted(b.draw.tolist())==list(range(start,start+size)), "Missing or duplicated draws")
        requirements((b.simulation_seed==b.draw+seed).all(), "Unrecognized seeds")
    requirements(g.patients.eq(lock["n"]).all(),"Wrong number of subjects")
    requirements(g.replica.eq(0).all() and g.variant.eq("reference").all(),"Wrong primary structure")


def assess(folder, early=False):
    lock = json.loads((folder/"lock.json").read_text(encoding="utf-8"))
    requirements(lock["hashes"]==hashes(),"The model, analysis plans or inputs differ from the lock.")
    primary = paired(read(folder/"primary.csv"))
    reps = lock["primary_per_seed"]
    check_rows(primary,lock,0,reps)
    stage_one = batch_precision(primary)
    stage_one.to_csv(folder/"initial_precision.csv",index=False)
    extension = (folder/"extension.csv").exists()
    if lock["n"]==2000:
        need = not bool(stage_one.adequate.iloc[0])
        if need and not extension:
            print(stage_one.to_string(index=False))
            raise RuntimeError("Precision rule requires --mode extend. Keep the original draws.")
        requirements(need==extension,"Extension was not indicated by stage one")
    if extension:
        extra = paired(read(folder/"extension.csv"))
        check_rows(extra, lock, reps, reps)
        primary = pd.concat([primary,extra],ignore_index=True)
    dist = distribution(primary)
    dist.to_csv(folder/"outcome_distribution.csv",index=False)
    report = batch_precision(primary) if extension else stage_one
    report.to_csv(folder/"precision.csv",index=False)
    threshold_grid(primary).to_csv(folder/"thresholds.csv",index=False)
    print(report.round(6).to_string(index=False),flush=True)
    if early:
        return
    all_alt = paired(read(folder/"sensitivity.csv"))
    requirements(all_alt.patients.eq(lock["n"]).all(),"Mismatched population sizes")
    subsize = lock["matched_per_seed"]
    matched = primary[primary.draw<subsize].copy()
    nested = all_alt[all_alt.replica>0]
    alt = all_alt[all_alt.replica==0]
    requirements(set(alt.variant)==set(lock["options"])|{"fine_grid"},"Missing structural alternative")
    requirements(len(nested)==len(matched)*3 and nested.variant.eq("reference").all(),"Incomplete replication")
    nested_error(pd.concat([matched,nested],ignore_index=True)).to_csv(folder/"nested_variation.csv",index=False)
    reduced = ["variant",*ID[:2],"replica","simulation_seed","joint","benefit","risk",*MEASURES]
    pd.concat([primary,all_alt])[reduced].to_csv(folder/"paired_endpoints.csv",index=False)
    summaries, comparison = [], []
    for i,(name,g) in enumerate([("reference",matched),*list(alt.groupby("variant"))]):
        last = min(10, subsize) if name=="fine_grid" else subsize
        requirements(len(g)==2*last and g.draw.between(0,last-1).all(), "Incomplete "+name)
        result = precision(g,39031+i)
        stats = {k+"_median":g[k].median() for k in MEASURES if k not in PRIMARY}
        pairs,switches = changes(g,matched,52294+i)
        summaries.append(dict(variant=name,**result,**stats,**switches))
        comparison.extend(dict(variant=name,**row) for row in pairs)
    pd.DataFrame(summaries).to_csv(folder/"sensitivity_summary.csv",index=False)
    pd.DataFrame(comparison).to_csv(folder/"paired_changes.csv",index=False)
    # Exposure-to-event dissociation, descriptive and conditional on the assumed sampling laws.
    records = []
    for name,g in [("all",primary), ("negative_beta",primary[primary.beta_S<0]),
                   ("nonnegative_beta",primary[primary.beta_S>=0]),
                   ("joint_target_met",primary[primary.joint])]:
        records.append(dict(draw_set=name,n=len(g),median_attended_rr=g.rate_ratio.median(),
                            median_latent_rr=g.vascular_rr.median(),
                            attended_improved_latent_unimproved=((g.rate_ratio<1)&(g.vascular_rr>=1)).sum(),
                            attended_target_latent_miss=((g.rate_ratio<=.75)&(g.vascular_rr>.75)).sum(),
                            joint_hits=g.joint.sum(),joint_with_latent_target=(g.joint&(g.vascular_rr<=.75)).sum()))
    pd.DataFrame(records).to_csv(folder/"observation_analysis.csv",index=False)
    print("Coverage, accounting, null checks, paired changes and nested variance complete.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=BASE/"results")
    parser.add_argument("--primary-only", action="store_true")
    args=parser.parse_args()
    assess(args.out,args.primary_only)
