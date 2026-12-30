"""Post-lock diagnostic of the move from aggregate fitting to forward HU simulation.

Same data as calibration. No refitting, clinical qualification or claims of
external validation. Report model variation and 40-person subgroup variation
separately. The 25 disjoint subgroups within a draw share parameters.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from src import acceptance, priors, simulate, vpop
from src.publication_model import model

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "publication" / "evaluation"
LABELS = ["q1", "median", "q3"]


def check_balance(pop, p):
    b = simulate.baseline(pop, p, p["des.hu_mgkg"])
    z = b["init"]
    errs = {}
    for g, suffix, share in (("low", "low", 1-z["F"]), ("high", "high", z["F"])):
        outflow = z["R_"+g] * (b["k_"+suffix+"_i"] + b["kD_i"]*z["D_"+g])
        errs["Hb "+g+" pool"] = np.max(np.abs(b["B_base"]*share-outflow))
    arc_hb = pop["retic"] * pop["mcv"] / 3 * 1e-4
    errs["reticulocyte count to mass"] = np.max(np.abs(b["B_base"] * b["retic_tau_days"] - arc_hb))
    return [dict(test=name, criterion="maximum absolute residual below 1e-10",
                 obtained=f"{float(v):.6g}", passed=bool(v < 1e-10)) for name,v in errs.items()]


def verification(p, posterior, n=1000):
    rng = np.random.default_rng(10931)
    lam, shape, drop = np.median(posterior, axis=0)
    p = {**p, "des.dropout": drop}
    pop = vpop.build_population(n, p, lam, shape, rng)
    st = simulate.make_streams(n, 364, rng, extended=True)
    rows, _, _ = acceptance.code_verification(pop, p, st)
    return pd.DataFrame(rows + check_balance(pop, p) + acceptance.pk_reproduction(p))


def quantiles(values, n=1000, group=40):
    x = np.asarray(values, dtype=float)[:n]
    if len(x) != n or not np.isfinite(x).all() or n % group:
        raise ValueError("Require complete, finite disjoint groups")
    return np.quantile(x, [.25, .5, .75]), np.quantile(x.reshape(-1,group), [.25,.5,.75],axis=1).T


def simulate_one(i, settings, posterior, n=2000, target_n=1000):
    rng = np.random.default_rng([5280049,i])
    lam, shape, drop = posterior[rng.integers(len(posterior))]
    theta = priors.draw(rng)
    theta.pop("__im_cl_scale")
    q = {**settings, **theta, "des.dropout":drop}
    pop = vpop.build_population(n,q,lam,shape,rng)
    st = simulate.make_streams(n,364,rng,extended=True)
    b = simulate.baseline(pop,q,q["des.hu_mgkg"])
    tab = simulate.exposure_tables(pop,q,0.,24.)
    res = simulate.simulate_arm(pop,q,b,tab,st,include_mortality=True)
    # Match the calibration screen, not the entire mixed-genotype trial population.
    limited = pop["prior_voc"] <= 10
    nonzero = res["person_years"] > 0
    observed = res["events"][nonzero]/res["person_years"][nonzero]
    t = np.where(rng.random(n)<drop, np.clip(rng.random(n),.10,.98),
                 np.clip(1+.03*rng.standard_normal(n),.90,1.08))
    rates = rng.poisson(lam*pop["frailty"]*t)/t
    record, subgroups = [], []
    for label,values in (
        ("Poisson with visit window, history 2-10",rates[limited]),
        ("Marked model, history 2-10",observed[limited[nonzero]]),
        ("Marked model, history 2 or more",observed)):
        overall, small = quantiles(values,target_n)
        record.append(dict(draw=i,mechanism=label,n=target_n,lam_ref=lam,frailty_shape=shape,
                           dropout=drop,history_gt10=int((~limited).sum()),generated=n,
                           no_follow_up=int((~nonzero).sum()),**dict(zip(LABELS,overall))))
        for j,v in enumerate(small):
            subgroups.append(dict(draw=i, group=j,mechanism=label,n=40,**dict(zip(LABELS,v))))
    return record, subgroups


def summary(p, records, subgroups):
    rows=[]
    for table in (pd.DataFrame(records),pd.DataFrame(subgroups)):
        for (label,n), group in table.groupby(["mechanism","n"], sort=False):
            for key in LABELS:
                low,med,high = np.quantile(group[key],[.025,.5,.975])
                ref = p["ev."+key] if "2-10" in label else np.nan
                rows.append(dict(mechanism=label,n_each=n,simulated_groups=len(group),
                                 parameter_draws=group.draw.nunique(),quantile=key,
                                 calibration_target=ref,lower=low,median=med,upper=high,
                                 median_error=med-ref))
    return pd.DataFrame(rows)


def main(draws=200):
    p = model()
    posterior = pd.read_csv(ROOT/"revised"/"mcmc_posterior_draws.csv").to_numpy()
    OUT.mkdir(parents=True, exist_ok=True)
    checks = verification(p,posterior)
    checks.to_csv(OUT/"numerical_checks.csv",index=False)
    print(checks[["test","passed"]].to_string(index=False),flush=True)
    records,subgroups=[],[]
    for i in range(draws):
        r,s = simulate_one(i,p,posterior)
        records.extend(r)
        subgroups.extend(s)
    result = summary(p, records,subgroups)
    pd.DataFrame(records).to_csv(OUT/"forward_draws.csv",index=False)
    result.to_csv(OUT/"forward_calibration.csv",index=False)
    print(result.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
