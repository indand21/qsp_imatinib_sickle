"""Post-lock checks of the two primary batches and event observation identity.

The split check describes Monte Carlo variation. It cannot establish an effect of
treatment. This script never selects draws, changes the precision rule or fits a model.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from src import priors
from src.publication_stats import paired, matches

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT/"publication"/"results"
PRIOR_FIELDS = {"mem.emax":"emax","mem.ec50":"ec50","rbc.K":"K","im.fu":"fu",
                "ev.beta_S":"beta_S","ev.beta_D":"beta_D","hu.cl":"hu_cl",
                "anc.supp_im":"anc_supp_im","ery.supp_im":"ery_supp_im",
                "plt.supp_im":"plt_supp_im","marrow.omega":"omega","__im_cl_scale":"im_cl_scale"}


def check_generation(g, posterior, seeds):
    if g.simulation_seed.duplicated().any() or set(g.batch)!={1,2}:
        raise ValueError("Duplicate seed or unexpected batch")
    calculated = []
    for batch,index,seed in g[["batch","draw","simulation_seed"]].itertuples(index=False):
        if seed != seeds[batch-1]+index:
            raise ValueError("Incorrect seed")
        theta = priors.draw(np.random.default_rng(seed))
        row = np.random.default_rng([seed,818]).integers(len(posterior))
        lam,shp,drop=posterior[row]
        calculated.append(dict(lam_ref=lam,frailty_shape=shp,dropout=drop,
                               **{v:theta[k] for k,v in PRIOR_FIELDS.items()}))
    calculated = pd.DataFrame(calculated)
    errors = {}
    for col in calculated:
        a,b=g[col].to_numpy(),calculated[col].to_numpy()
        matches(a,b,"seed replay "+col)
        errors[col]=float(np.max(np.abs(a-b)))
    return errors


def summarize_split(x):
    v = x.to_numpy()
    a,b = np.split(v,2)
    return dict(median1=np.median(a),median2=np.median(b),mean1=a.mean(),mean2=b.mean(),
                standardized_mean_difference=(a.mean()-b.mean())/np.sqrt((a.var(ddof=1)+b.var(ddof=1))/2)
                    if max(a.std(),b.std())>0 else 0.)


def batch_check(g, errors):
    table=[]
    for k in [*errors, "membrane_effect","rate_ratio","excess_signal_pp","vascular_rr"]:
        table.append(dict(variable=k,max_abs_input_error=errors.get(k),**summarize_split(g[k])))
    return pd.DataFrame(table)


def flow(g, label):
    # Since all ACS episodes are observed by assumption, only non-ACS episodes
    # can be redistributed. Do not attribute this accounting identity causally.
    attended = g.benefit
    underlying = g.vascular_rr<=.75
    return dict(batch=label,n=len(g),attended_hits=int(attended.sum()),latent_hits=int(underlying.sum()),
                attended_only_hits=int((attended & ~underlying).sum()),latent_only_hits=int((underlying & ~attended).sum()),
                both_rate_targets=int((attended & underlying).sum()),joint_hits=int(g.joint.sum()),
                joint_also_latent=int((g.joint & underlying).sum()),
                attended_lower=int((g.rate_ratio<1).sum()),
                attended_lower_latent_not_lower=int(((g.rate_ratio<1)&(g.vascular_rr>=1)).sum()),
                risk_hits=int(g.risk.sum()),
                attendance_ratio_median=g.attendance_ratio.median(),
                log_attendance_mean=np.log(g.attendance_ratio).mean(),
                log_event_mean=np.log(g.vascular_rr).mean(),log_attended_mean=np.log(g.rate_ratio).mean())


def sign_diagnostic(g):
    """Describe sign dependence and near ties without changing any draw weights."""
    if ((g.beta_D<0)!=(g.beta_S<0)).any():
        raise ValueError("Expected linked susceptibility and injury signs")
    rows=[]
    for name,x in (("all",g),("negative",g[g.beta_S<0]),("nonnegative",g[g.beta_S>=0])):
        if not len(x):
            continue
        discordant=(x.rate_ratio<1)&(x.vascular_rr>=1)
        rows.append(dict(slope=name,n=len(x),attended_lower=int((x.rate_ratio<1).sum()),
                         attended_lower_latent_not_lower=int(discordant.sum()),
                         equal_latent=int((discordant&(x.vascular_rr==1)).sum()),
                         latent_up_at_least_one_pct=int((discordant&(x.vascular_rr>=1.01)).sum()),
                         attended_target_only=int(((x.rate_ratio<=.75)&(x.vascular_rr>.75)).sum()),
                         both_rate_targets=int(((x.rate_ratio<=.75)&(x.vascular_rr<=.75)).sum()),
                         joint=int(x.joint.sum()),joint_and_latent=int((x.joint&(x.vascular_rr<=.75)).sum()),
                         median_attended_rr=x.rate_ratio.median(),median_latent_rr=x.vascular_rr.median()))
    return pd.DataFrame(rows)


def main(folder=RESULTS):
    read = lambda path: pd.read_csv(path,float_precision="round_trip")
    lock = json.loads((folder/"lock.json").read_text(encoding="utf-8"))
    raw=read(folder/"primary.csv")
    if (folder/"extension.csv").exists():
        raw=pd.concat([raw,read(folder/"extension.csv")],ignore_index=True)
    g=paired(raw).sort_values(["batch","draw"]).reset_index(drop=True)
    if g.batch.value_counts().nunique()!=1 or sorted(g.batch.unique())!=[1,2]:
        raise ValueError("Need two equal batches")
    posterior=read(ROOT/"revised"/"mcmc_posterior_draws.csv").to_numpy()
    errors=check_generation(g,posterior,lock["seeds"])
    reference=raw.loc[raw.arm.eq("control")].sort_values(["batch","draw"])
    g["attendance_ratio"]=g.attended_episode_share/reference.attended_episode_share.to_numpy()
    delta = g.rate_ratio-g.vascular_rr*g.attendance_ratio
    matches(delta,0.,"attended RR decomposition")
    checks=batch_check(g,errors)
    checks.to_csv(folder/"batch_diagnostics.csv",index=False)
    overview=pd.DataFrame([flow(g,"pooled"),*[flow(part,i) for i,part in g.groupby("batch")]])
    overview.to_csv(folder/"event_accounting.csv",index=False)
    sign_diagnostic(g).to_csv(folder/"slope_diagnostic.csv",index=False)
    # Conditional random redistribution of the observed hits into two equally
    # sized sets. This descriptive tail area was chosen after seeing the split.
    n=len(g)
    successes=int(g.joint.sum())
    high=int(g.groupby("batch").joint.sum().max())
    tail=min(1.,2.*hypergeom.sf(high-1,n,successes,n//2))
    diagnostic=dict(post_lock_exploration=True, unique_seeds=int(g.simulation_seed.nunique()),
                    input_values_replayed=int(len(g)*len(errors)),max_abs_input_error=max(errors.values()),
                    max_abs_rr_identity_error=float(delta.abs().max()),
                    conditional_split_tail_area=float(tail),
                    interpretation="Descriptive Monte Carlo split only. No change to stopping rule or clinical inference.")
    (folder/"primary_audit.json").write_text(json.dumps(diagnostic,indent=2)+"\n",encoding="utf-8")
    print(overview.round(5).to_string(index=False))
    print(diagnostic)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=RESULTS,
                        help="Directory containing the run to audit, also receives the audit tables.")
    main(parser.parse_args().out)
