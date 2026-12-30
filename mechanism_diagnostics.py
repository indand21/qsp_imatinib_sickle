"""Post-lock algebraic diagnostics. No recalibration or donor observations.

All calculations are conditional on this model. In particular the attendance
bound is a statement about population mark probabilities, not realized counts.
"""
import numpy as np
import pandas as pd
from scipy.special import expit, logit

from src import vpop
from src.dynamic_exposure import ImatinibPK
from src.publication_model import ROOT, model

BASE=ROOT/"publication"
OUTPUT=BASE/"evaluation"


def attendance(engagement, coefficient, baseline, acs_given_care):
    x=np.asarray(engagement,dtype=float)
    if not (0<baseline<1 and 0<=acs_given_care<1 and np.isfinite(coefficient)
            and np.isfinite(x).all() and np.all((0<=x)&(x<=1))):
        raise ValueError("Invalid episode mark probabilities")
    a=baseline*acs_given_care
    q=(baseline-a)/(1.-a)
    return a+(1.-a)*expit(logit(q)-coefficient*x)


def observation_bounds(p, target=.75):
    b,a=p["ev.p_care"],p["ev.p_acs"]
    baseline_acs=b*a
    shift=logit((b-baseline_acs)/(1-baseline_acs))-logit((target*b-baseline_acs)/(1-baseline_acs))
    data=[]
    for coefficient in (0.,.35,.60,.70):
        relative=attendance(1.,coefficient,b,a)/b
        data.append(dict(max_log_odds_shift=coefficient,baseline_care=b,all_episode_acs=baseline_acs,
                         care_fraction_at_saturation=relative*b,attendance_ratio_min=relative,
                         attended_target=target,maximum_latent_ratio_at_target=target/relative,
                         required_shift_if_latent_unchanged=shift))
    return pd.DataFrame(data)


def partition_check(p, n=80, days=90):
    """A common scaling of partition and potency is invisible to membrane effects."""
    rng=np.random.default_rng(92857)
    pop=vpop.build_population(n,p,3.4,.69,rng)
    doses=rng.random((days,2,n))<.8
    doses[20:27]=False
    rows=[]
    for method in ("power","haouala"):
        for multiplier in (1.,1./3.,3.):
            settings={**p,"im_bind_model":method,"rbc.K":p["rbc.K"]*multiplier,
                      "mem.ec50":p["mem.ec50"]*multiplier}
            pk=ImatinibPK(pop,settings,100.,12.)
            values=[pk.step(morning,evening) for morning,evening in doses]
            c=np.array([z["c_rbc"] for z in values])
            e=np.array([z["ebar"] for z in values])
            if multiplier==1.:
                c0,e0=c,e
            err_c,err_e=np.max(abs(c-multiplier*c0)),np.max(abs(e-e0))
            if max(err_c,err_e)>1.e-12:
                raise ArithmeticError("Scale invariance failed")
            rows.append(dict(binding=method,patients=n,days=days,partition=settings["rbc.K"],
                             ec50_umol_L=settings["mem.ec50"],multiplier=multiplier,
                             mean_effect_site_umol_L=c.mean(),mean_inhibition=e.mean(),
                             max_abs_concentration_scaling_error=err_c,max_abs_inhibition_change=err_e))
    return pd.DataFrame(rows)


def turnover_index():
    """Ratio of reported group summaries, only a compatibility diagnostic.

    At steady state with mean cell hemoglobin proportional to MCV, the ratio
    lifespan / detectable residence is proportional to Hb / (MCV times ARC).
    The table does not estimate lifetimes of individual participants.
    """
    sets=[]
    for name in ("public_comparisons","development_checks","kinshasa_checks"):
        df=pd.read_csv(OUTPUT/(name+".csv"))
        if name=="kinshasa_checks":
            vals=pd.read_csv(BASE/"inputs"/"kinshasa.csv").set_index("day")
        for (g,t),block in df[df.model.eq("reference")].groupby(["group","day"]):
            mat=block.set_index("marker")
            if "retic" not in mat.index or g.startswith("Tanzania"):
                continue
            use_hb=g!="Kinshasa"
            if use_hb and not {"hb","mcv"}.issubset(mat.index):
                continue
            def ratio(marker):
                row=mat.loc[marker]
                if row.measure=="ratio_of_means":
                    return row.observed
                if row.measure not in ("mean","median"):
                    raise ValueError("Need levels at each visit")
                return row.observed/row.baseline
            mcv,arc=ratio("mcv"),ratio("retic")
            for hb in ([ratio("hb")] if use_hb else [.9,1.,1.1]):
                change=hb/(arc*mcv)
                if not use_hb and not np.isclose(arc,vals.loc[t,"retic"]/vals.loc[0,"retic"]):
                    raise ValueError("Kinshasa ratio differs from source")
                sets.append(dict(group=g,day=t,relative_hemoglobin=hb,hemoglobin_available=use_hb,
                                 relative_mcv=mcv,relative_reticulocytes=arc,
                                 relative_lifespan_over_residence=change,
                                 relative_residence_if_lifespan_constant=1./change,
                                 min_denom=int(mat.nominal_n.min()),max_denom=int(mat.nominal_n.max()),
                                 statistic=mat.loc["mcv","measure"]))
    return pd.DataFrame(sets)


if __name__=="__main__":
    q=model()
    for label,table in (("attendance_bounds",observation_bounds(q)),("partition_invariance",partition_check(q)),
                        ("turnover_diagnostic",turnover_index())):
        table.to_csv(OUTPUT/(label+".csv"),index=False)
        print(label,len(table),"records")
