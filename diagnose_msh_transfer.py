"""Post-lock MSH transfer and ACS marking diagnostics using published aggregates.

Do not apply the inversions to the treatment model. They condition on hypothetical
episode counts, ignore model uncertainty and are intended to explain lack of fit.
"""
import json

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import binomtest

from evaluate_msh import ARM_N, OBS, OUT, ROOT, SEED, WEEKS, match_msh, metrics, model, simulate_trial
from src.simulate import make_streams

CASES = [
    ("historical", (.12,.045), False, 91),
    ("same_scales_as_addon", (.05,.02), False, 91),
    ("no_forward_uplift", (.12,.045), True, 91),
    ("same_scales_no_uplift", (.05,.02), True, 91),
    ("longer_horizon", (.12,.045), False, 97)
]


def streams_through(n, weeks):
    """Keep all original 91-week streams and individual withdrawal uniforms."""
    if weeks < WEEKS:
        raise ValueError("Shorter horizon would not retain the 91-week sequence")
    original=make_streams(n,WEEKS*7,np.random.default_rng(SEED+1),extended=True)
    if weeks==WEEKS:
        return original
    extra=make_streams(n,(weeks-WEEKS)*7,np.random.default_rng(SEED+2),extended=True)
    return {k:(np.concatenate([v,extra[k]],axis=1) if v.ndim==2 else v)
            for k,v in original.items()}


def acs_risk(counts, a):
    """Expected proportion with any ACS for fixed underlying episode counts."""
    n=np.asarray(counts,float)
    if (not np.isfinite(n).all() or n.ndim!=1 or len(n)==0 or (n<0).any()
            or (n!=np.floor(n)).any() or not 0<=a<=1):
        raise ValueError("Expected nonnegative episode counts and a probability")
    if a==1:
        return float(np.mean(n>0))
    return float(np.mean(-np.expm1(n*np.log1p(-a))))


def inverse_mark(counts, target):
    if not 0<=target<=1:
        raise ValueError("Target must be a probability")
    high=acs_risk(counts,1.)
    if high==0 or target>high:
        return np.nan
    return brentq(lambda a:acs_risk(counts,a)-target,0.,1.,xtol=1e-14)


def assess(pop,q,case):
    name,floors,remove,weeks=case
    calibration=json.loads((ROOT/"revised"/"run_metadata.json").read_text(encoding="utf-8"))["calibration"]
    baseline=calibration["lam_ref"]
    # Holding people and the selection history fixed isolates the forward intensity.
    if remove:
        pop={**pop,"lam_ref":np.full_like(pop["lam_ref"],baseline)}
    n=len(pop["wt"])
    participants=np.arange(n)
    hu,pbo=simulate_trial(pop,q,scale_floors=floors,weeks=weeks,streams=streams_through(n,weeks))
    a=q["ev.p_acs"]*q["ev.p_care"]
    cases=[]
    for arm,arm_n,r in zip(("hu","placebo"),ARM_N,(hu,pbo)):
        m=metrics(r,participants,arm=="hu")
        counts=r["vascular_episodes"]
        observed=OBS[arm]["acs_pct"]/100
        ci=binomtest(round(arm_n*observed),arm_n).proportion_ci(method="exact")
        target,lo,hi=[inverse_mark(counts,y) for y in (observed,ci.low,ci.high)]
        cases.append(dict(case=name,arm=arm,virtual_people=n,trial_n=arm_n,weeks=weeks,
                          multiplier=pop["lam_ref"][0]/baseline,s_floor=floors[0],d_floor=floors[1],
                          followup_months=r["obs_days"].mean()/30.4375,
                          observed_acs_risk=observed,assumed_mark=a,expected_acs_risk=acs_risk(counts,a),
                          implied_mark=target,conditional_mark_lo=lo,conditional_mark_hi=hi,
                          underlying_episodes_per_person=counts.mean(),**m))
    for rec in cases:
        rec["ratio_of_medians"]=cases[0]["rate"]/cases[1]["rate"]
    return cases


def main():
    q={**model(),"des.dropout":.12}
    pop=match_msh(q,4000)
    records=[r for case in CASES for r in assess(pop,q,case)]
    frame=pd.DataFrame(records)
    saved=pd.read_csv(OUT/"msh_checks.csv")
    for r in records[:2]:
        for row in saved[(saved.model=="reference")&(saved.arm==r["arm"])].itertuples():
            if row.status!="unevaluable":
                np.testing.assert_allclose(r[row.endpoint],row.predicted,atol=1e-10,rtol=0.)
    for arm in ["hu","placebo"]:
        fixed=frame[(frame.arm==arm)&(frame.weeks==WEEKS)]
        if fixed.followup_months.nunique()!=1 or (arm=="hu" and fixed.max_dose_pct.nunique()!=1):
            raise ArithmeticError("Event assumptions affected follow-up or titration")
    frame.to_csv(OUT/"msh_transfer.csv",index=False)
    print(frame[["case","arm","followup_months","rate","first_month","second_month",
                 "expected_acs_risk","implied_mark","conditional_mark_lo","conditional_mark_hi",
                 "max_dose_pct"]].round(4).to_string(index=False))


if __name__=="__main__":
    main()
