"""Post-lock comparison of MSH proportions ever flagged in two public summaries.

This is a descriptive diagnostic. Publication results are neither replaced nor
refitted. Per-visit operational flags and a recorded dose change need not agree.
"""
import numpy as np
import pandas as pd
from scipy.stats import binom

from evaluate_msh import ARM_N, OUT, SEED, WEEKS, match_msh, model, simulate_trial
from src import simulate
from src.msh_observed import flags

SOURCE="https://biolincc.nhlbi.nih.gov/media/studies/MSH/PFU_Protocol.pdf#page=2"
REVIEW="https://pmc.ncbi.nlm.nih.gov/articles/PMC9435593/"
REPORTS={
    "hu": {"follow_up_summary": .79, "review_modified": 120/152},
    "placebo": {"follow_up_summary": .35, "review_modified": 54/147},
}


def measurement(snap,draw,q,day):
    shared=np.maximum(1+q["assay.cv"]*draw,.5)
    values=[snap[k]*shared for k in ("anc","plt","hb","retic")]
    cv=q.get("cbc.extra_cv",0.)
    if cv:
        sigma=np.sqrt(np.log1p(cv**2))
        z=np.random.default_rng([q["cbc.seed"],day-1]).lognormal(-.5*sigma**2,sigma,(3,len(draw)))
        for col,factor in zip((0,1,3),z):
            values[col]*=factor
    return values


def classify_trajectory(pop,r,streams,q,arm):
    hb0=pop["hb"]
    before=flags(pop["anc"],pop["plt"],hb0,pop["retic"],hb0)
    seen={k:np.zeros(len(hb0),bool) for k in before}
    first=np.full(len(hb0),-1,dtype=int)
    for day,snap in sorted(r["snapshots"].items()):
        labs=measurement(snap,streams["assay"][:,day-1],q,day)
        detected=flags(*labs,hb0)
        for k in seen:
            seen[k]|=snap["observed"] & detected[k]
        first[(first<0)&seen["protocol_toxic"]]=day
    if arm=="hu":
        np.testing.assert_array_equal(seen["simulator_toxic"],r["signal"])
        np.testing.assert_array_equal(seen["simulator_toxic"],r["n_holds"]>0)
    else:
        # Placebo observations in simulate_arm use the usual four thresholds.
        basic=seen["low_anc"]|seen["low_platelets"]|seen["low_arc_and_hb"]
        if np.any(basic&~r["signal"]) or np.any(r["signal"]&~seen["protocol_toxic"]):
            raise ValueError("Recorded placebo signal inconsistent with visit replay")
    return seen,before,first


def evaluate(pop,q,case):
    n=len(pop["hb"])
    streams=simulate.make_streams(n,WEEKS*7,np.random.default_rng(SEED+1),extended=True)
    days=list(range(14,WEEKS*7+1,14))
    outputs=simulate_trial(pop,q,streams=streams,capture_days=days)
    rows=[]
    for arm,r,nominal in zip(("hu","placebo"),outputs,ARM_N):
        seen,before,first=classify_trajectory(pop,r,streams,q,arm)
        for k,y in seen.items():
            source=target=None
            if k=="protocol_toxic":
                source,target=SOURCE,REPORTS[arm]["follow_up_summary"]
            elif k=="review_proxy":
                source,target=REVIEW,REPORTS[arm]["review_modified"]
            # Equivalent to resampling n_arm individuals with replacement from
            # Bernoulli flags. Intervals are conditional on this simulated cohort.
            low,high=binom.ppf([.05,.95],nominal,y.mean())/nominal
            rows.append(dict(case=case,arm=arm,definition=k,virtual_n=n,nominal_n=nominal,
                             starting_flags=before[k].sum(),ever_n=y.sum(),predicted_pct=100*y.mean(),
                             among_initially_clear_pct=100*y[~before[k]].mean(),
                             simulation_p05_pct=100*low,simulation_p95_pct=100*high,
                             reported_pct=None if target is None else 100*target,
                             source=source,comparison="descriptive only" if target is not None else "model only",
                             last_visit_day=days[-1],flagged_by_week24_pct=(
                                 100*np.mean((first>0)&(first<=168)) if k=="protocol_toxic" else None)))
    return rows


def main():
    q={**model(),"des.dropout":.12,"cbc.seed":7192}
    pop=match_msh(q,4000)
    settings={"reference":{},"visit_variation":{"cbc.extra_cv":.15},
              "double_visit_variation":{"cbc.extra_cv":.30},
              "variable_residence":{"ery.residence_elasticity":1.}}
    rows=[row for label,pars in settings.items() for row in evaluate(pop,{**q,**pars},label)]
    result=pd.DataFrame(rows)
    historical=pd.read_csv(OUT/"msh_process.csv").set_index("model")
    for label in settings.keys() & set(historical.index):
        row=result[(result.case==label)&(result.arm=="hu")&(result.definition=="simulator_toxic")]
        np.testing.assert_allclose(row.predicted_pct.item(),historical.loc[label,"any_interruption_pct"])
    result.to_csv(OUT/"msh_counts.csv",index=False)
    print(result.pivot(index=["case","arm"],columns="definition",values="predicted_pct").round(2).to_string())


if __name__=="__main__":
    main()
