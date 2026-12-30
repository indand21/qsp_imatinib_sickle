"""Recompute selected complete arm pairs, checking every recorded column.

This audit uses the stored inputs and model, not an independent reimplementation.
It never rewrites the comparison tables. Use verify_publication.R for independent
count, rate, incidence and Monte Carlo calculations.
"""
import argparse
import json
from pathlib import Path
import platform
import numpy as np
import pandas as pd
import scipy
from joblib import Parallel, delayed, parallel_config

from run_publication import BASE, POST, SEEDS, hashes, read, run_pair, sensitivity
from src.publication_model import model


def check_frame(got, stored):
    if set(stored.columns) != set(got.columns):
        raise ValueError("Arm record schema changed")
    stored = stored.sort_values("arm").reset_index(drop=True)
    got = got[stored.columns].sort_values("arm").reset_index(drop=True)
    if len(got) != 2 or got.arm.nunique() != 2 or got.arm.tolist() != stored.arm.tolist():
        raise ValueError("Arm identity or count changed")
    diff = {}
    for col in got.columns:
        if pd.api.types.is_numeric_dtype(stored[col]):
            a, b = (df[col].to_numpy(dtype=float) for df in (got, stored))
            if np.isinf(a).any() or np.isinf(b).any():
                raise ValueError("Infinite estimate in "+col)
            atol = 0 if pd.api.types.is_integer_dtype(stored[col]) else 1e-10
            np.testing.assert_allclose(a,b,rtol=0.,atol=atol,equal_nan=True,err_msg=col)
            diff[col] = float(np.max(np.abs(a-b)[np.isfinite(a)],initial=0.))
        else:
            pd.testing.assert_series_equal(got[col],stored[col],check_dtype=False,check_exact=True)
    return max(diff.values()), sum(v>0 for v in diff.values()), len(diff)


def selected(lock, full, early):
    n = lock["primary_per_seed"]
    k = lock["matched_per_seed"]
    pairs = [("reference",batch,i,0) for batch in (1,2)
             for i in sorted({0,n//2,n-1} if full else {0})]
    if not early:
        cases = list(lock["options"]) if full else ["no_effect","strong_care","marrow_double"]
        pairs += [(case,1+j%2,(7*j+3)%k,0) for j,case in enumerate(cases)]
        pairs += [("reference",2,k-1,3),("fine_grid",1,min(10,k)-1,0)]
    return pairs


def replay(folder, jobs=1, full=False, early=False):
    lock=json.loads((folder/"lock.json").read_text(encoding="utf-8"))
    q=model()
    if lock["hashes"] != hashes() or lock["model"] != q or lock["options"] != sensitivity(q):
        raise ValueError("Frozen inputs, options or parameters differ from the supplied files")
    if list(SEEDS)!=lock["seeds"]:
        raise ValueError("Different seed schedule")
    post=read(POST)[["lam_ref","frailty_shape","dropout"]].to_numpy()
    primary=read(folder/"primary.csv")
    alt=read(folder/"sensitivity.csv") if not early else None
    options = {**lock["options"],"reference":{},
               "fine_grid":{"des.dt":q["des.dt"]/2,"im.step_h":.5}}
    steps = selected(lock,full,early)
    with parallel_config(backend="loky",inner_max_num_threads=1):
        rows=Parallel(n_jobs=jobs)(delayed(run_pair)(v,options[v],b-1,i,lock["n"],post,q,r)
                                  for v,b,i,r in steps)
    checks=[]
    for (v,b,i,r),result in zip(steps,rows):
        data = primary if v=="reference" and r==0 else alt
        group = data[(data.variant==v)&(data.batch==b)&(data.draw==i)&(data.replica==r)]
        error, changed, fields=check_frame(pd.DataFrame(result),group)
        checks.append(dict(variant=v,batch=b,draw=i,replica=r,patients=lock["n"],
                           max_error=error,numeric_columns=fields,all_columns=len(group.columns),
                           nonidentical_numeric_columns=changed,passed=True))
    return dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                pandas=pd.__version__,platform=platform.system(),pairs=len(checks),
                max_abs_error=max(x["max_error"] for x in checks),tolerance=1e-10,
                numeric_criteria="zero absolute error for integers, 1e-10 for floats, same missingness",
                results=checks)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=BASE/"results")
    parser.add_argument("--jobs",type=int,default=1)
    parser.add_argument("--all-variants",action="store_true",help="Check a pair for every alternative")
    parser.add_argument("--primary-only",action="store_true")
    parser.add_argument("--out",type=Path,help="Optional new JSON report")
    a=parser.parse_args()
    report=replay(a.results,a.jobs,a.all_variants,a.primary_only)
    if a.out:
        a.out.parent.mkdir(exist_ok=True,parents=True)
        with a.out.open("x",encoding="utf-8") as f:
            json.dump(report,f,indent=2)
            f.write("\n")
    print(json.dumps({k:v for k,v in report.items() if k!="results"},indent=2))
