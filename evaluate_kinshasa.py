"""Supplementary public diagnostic, without any change to the locked parameters."""

import numpy as np
import pandas as pd
from evaluate_public import anchor, comparison, OUT
from src import vpop
from src.publication_model import ROOT, model, previous, replay

SOURCE=ROOT/"publication"/"inputs"/"kinshasa.csv"
SEED=462819
RANGES={"hbf":(2.28,14.999),"retic":(30.,900.),"mcv":(55.,135.),"plt":(80.,1200.)}


def kinshasa_population(base, q, n=2730):
    # Nominal ages from the reported 41 female / 29 male starters. The
    # age-dependent renal covariate is not used for this Paule HU replay.
    override={"age":("norm",(41*24.5+29*24)/70,5.,18.,40.)}
    for k,(lo,hi) in RANGES.items():
        family=vpop.MARGINALS[k][0]
        sd=base[k+"_sd"]/(base[k] if family=="lognorm" else 1)
        override[k]=(family,base[k],sd,lo,hi)
    pop=vpop.build_population(n,q,3.,.8,np.random.default_rng(SEED),
                              min_prior_voc=0,marginal_overrides=override,hbss_only=True)
    for k,(lo,hi) in RANGES.items():
        pop[k]=anchor(pop[k],base[k],True,lo,hi)
    return pop


def histories(n):
    scheduled=np.repeat([15.,20.,25.,30.],182)
    phase=np.random.default_rng(SEED+1).integers(0,7,size=n)
    active=(np.arange(728)[:,None]+phase[None,:])%7 < 5
    return {"reference":scheduled,"fixed_15":np.full(728,15.),
            "cap_20":np.minimum(20.,scheduled),"delivery_80":scheduled*.8,
            "five_per_week":scheduled[:,None]*active*7./5.}


def extreme_means(values,keep,entered):
    """Smallest and largest subgroup means of a given size. No selection model."""
    ordered=np.sort(values)
    n=round(len(values)*keep/entered)
    if n<1 or n>len(values) or n*entered!=len(values)*keep:
        raise ValueError("Retention fraction must correspond to a whole number of virtual people")
    return ordered[:n].mean(),ordered[-n:].mean()


def evaluate(n=2730):
    q=model()
    data=pd.read_csv(SOURCE)
    base=data.iloc[0]
    pop=kinshasa_population(base,q,n)
    schedules=histories(n)
    records=[]
    for variant in [*schedules, "prior","variable_residence"]:
        p=previous() if variant=="prior" else q
        if variant=="variable_residence":
            p={**q,"ery.residence_elasticity":1.}
        schedule=schedules.get(variant,schedules["reference"])
        obs=replay(pop,{**p,"hu_pk_model":"paule"},schedule,[364,728],seed=SEED+2)
        for row in data.iloc[1:].to_dict("records"):
            day=row["day"]
            indices=np.random.default_rng([SEED,day]).integers(0,n,size=(2000,row["n"]))
            for k in RANGES:
                values=obs[day][k]
                comp=comparison(k,pop[k],values,"mean",row[k],base[k],indices)
                lower,upper=extreme_means(values,row["n"],70)
                l39,u39=extreme_means(values,row["n"],39)
                records.append(dict(study="Kabuyi",group="Kinshasa",model=variant,day=day,
                                    n_virtual=n,nominal_n=row["n"],source=row["source"],
                                    baseline_n=39,baseline=base[k],baseline_sd=base[k+"_sd"],
                                    simulated_baseline_mean=pop[k].mean(),
                                    simulated_baseline_sd=pop[k].std(ddof=1),observed_sd=row[k+"_sd"],
                                    predicted_sd=values.std(ddof=1),minimum_mean_from_70=lower,
                                    maximum_mean_from_70=upper,minimum_mean_from_39=l39,
                                    maximum_mean_from_39=u39,**comp))
    return pd.DataFrame(records)


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    out=evaluate()
    out.to_csv(OUT/"kinshasa_checks.csv",index=False)
    print(out[(out.model=="reference") | (out.marker=="retic")][
        ["day","model","marker","observed","predicted","simulation_p05","simulation_p95",
         "minimum_mean_from_70","minimum_mean_from_39","status"]].round(2).to_string(index=False))
