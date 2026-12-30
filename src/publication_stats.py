"""Draw-level uncertainty and simulation precision. No inference on real treated adults."""
import numpy as np
import pandas as pd
from scipy.stats import binomtest

ID = ["batch","draw","variant","replica"]
PARAMETERS = ["simulation_seed","lam_ref","frailty_shape","dropout","hu_cl","im_cl_scale",
              "ec50","emax","K","beta_S","beta_D","omega","anc_supp_im","plt_supp_im","ery_supp_im","fu"]
PRIMARY = ["rate_ratio","excess_signal_pp"]
MEASURES = PRIMARY + ["rate","control_rate","signal_risk","control_signal_risk","excess_latent_pp",
                      "events_avoided_per_100py","vascular_rr","delta_acs_rate","delta_home_pain_days",
                      "delta_attended_pp","days_off_hu","delta_hu_policy_loss_pp",
                      "membrane_effect","unbound_umol","red_cell_umol","delta_sig_retic_pp",
                      "delta_sig_anc_pp","delta_sig_plt_pp","safety_n","person_years"]


def matches(x,y,description):
    if not np.allclose(x,y,atol=1e-9,rtol=0):
        raise ValueError("Inconsistent " + description)


def paired(df):
    if df.duplicated(ID+["arm"]).any() or df.empty:
        raise ValueError("Empty or duplicated arms")
    if not set(df.arm).issubset({"control","primary_addon","schedule_test"}):
        raise ValueError("Unknown arm")
    for field,count in (("rate","event_count"),("vascular_rate","latent_count"),
                        ("acs_rate","acs_count"),("home_episode_rate","home_count")):
        matches(df[field],df[count]/df.person_years,field)
    matches(df.event_count+df.home_count,df.latent_count,"episode accounting")
    matches(df.event_count/df.latent_count,df.attended_episode_share,"attendance")
    if (df.acs_count>df.event_count).any() or (df.safety_n<=0).any() or (df.safety_n>df.patients).any():
        raise ValueError("Invalid event or eligibility counts")
    c = df[df.arm=="control"].set_index(ID).sort_index()
    a = df[df.arm!="control"].set_index(ID).sort_index().copy()
    if not c.index.equals(a.index) or not a.index.is_unique:
        raise ValueError("Missing or extra pair")
    for col in PARAMETERS+["patients","safety_n","person_years","completed_n","deaths_pct"]:
        matches(a[col],c[col],col)
    matches(a.rate_ratio,a.rate/c.rate,"rate ratio")
    matches(a.events_avoided_per_100py,100*(c.rate-a.rate),"absolute events")
    matches(a.excess_signal_pp,a.signal_risk-c.signal_risk,"signal difference")
    matches(a.excess_latent_pp,a.latent_signal_risk-c.latent_signal_risk,"latent signal difference")
    matches(c.rate_ratio,1,"control ratio")
    matches(c.excess_signal_pp,0.,"control signal difference")
    a["control_rate"] = c.rate
    a["control_signal_risk"] = c.signal_risk
    a["vascular_rr"] = a.vascular_rate/c.vascular_rate
    a["delta_acs_rate"] = a.acs_rate-c.acs_rate
    a["delta_home_pain_days"] = a.home_pain_days_py-c.home_pain_days_py
    a["delta_attended_pp"] = 100*(a.attended_episode_share-c.attended_episode_share)
    a["delta_hu_policy_loss_pp"] = a.pct_hu_policy_lost-c.pct_hu_policy_lost
    for k in ("retic","anc","plt"):
        a["delta_sig_"+k+"_pp"] = a["sig_"+k]-c["sig_"+k]
    if not np.isfinite(a[MEASURES].to_numpy()).all():
        raise ValueError("Undefined endpoint")
    care = a.scenario.isin(["pain_only","biomarker_only"])
    matches(a.loc[care,"vascular_rr"],1.,"latent null")
    matches(a.loc[care,"delta_acs_rate"],0.,"acute chest syndrome null")
    matches(a.loc[a.scenario=="biomarker_only","rate_ratio"],1.,"biomarker-only null")
    a["benefit"] = a.rate_ratio<=.75
    a["risk"] = a.excess_signal_pp<=5.
    a["joint"] = a.benefit & a.risk
    return a.reset_index()


def precision(g, seed=77182, reps=2000):
    """Mean and median errors refer to Monte Carlo integration conditional on the saved fit."""
    n = len(g)
    if n<2 or g.duplicated(["batch","draw"]).any():
        raise ValueError("Need one row per independent parameter draw")
    hit = int(g.joint.sum())
    ci = binomtest(hit,n).proportion_ci(method="exact")
    row = dict(n=n, joint_hits=hit, joint_fraction=hit/n,mc_low=ci.low,mc_high=ci.high,
               width_pp=100*(ci.high-ci.low),benefit_hits=int(g.benefit.sum()),risk_hits=int(g.risk.sum()))
    rng = np.random.default_rng(seed)
    idx = rng.integers(n,size=(reps,n))
    for k,lim in zip(PRIMARY,[.02,.5]):
        x = g[k].to_numpy()
        se = np.std(x,ddof=1) / np.sqrt(n)
        medians = np.median(x[idx],axis=1)
        med_se = np.std(medians,ddof=1)
        low,high = np.quantile(medians,[.025,.975])
        row.update({k+"_mean":x.mean(), k+"_median":np.median(x), k+"_mcse_mean":se,
                    k+"_mcse_median":med_se,k+"_median_mc_lo":low,k+"_median_mc_hi":high,
                    k+"_adequate":bool(max(se,med_se)<lim)})
    row["adequate"] = bool(row["width_pp"]<=2 and all(row[k+"_adequate"] for k in PRIMARY))
    return row


def threshold_grid(g):
    records = []
    for rr in (.65,.75,.85):
        for pp in (2.,5.,10.):
            hits = int(((g.rate_ratio<=rr)&(g.excess_signal_pp<=pp)).sum())
            ci = binomtest(hits,len(g)).proportion_ci(method="exact")
            records.append(dict(limit_rr=rr,limit_pp=pp,hits=hits,draws=len(g),fraction=hits/len(g),
                                mc_low=ci.low,mc_high=ci.high))
    return pd.DataFrame(records)


def distribution(g):
    rows = []
    for k in MEASURES:
        x = g[k].to_numpy()
        low,median,high = np.quantile(x,[.025,.50,.975])
        rows.append(dict(endpoint=k, n=len(g), draw_p025=low, median=median, draw_p975=high,
                         mean=x.mean(),sd=x.std(ddof=1)))
    return pd.DataFrame(rows)


def nested_error(g):
    by = g.groupby(["batch","draw"])
    if not by.replica.apply(lambda s: sorted(s)==[0,1,2,3]).all():
        raise ValueError("Each outer draw needs four cohort/event replications")
    if not by[PARAMETERS].nunique().eq(1).all().all():
        raise ValueError("Outer parameters changed within a nested replication")
    mixed = (by.joint.nunique()>1)
    pairwise = by.joint.sum() * (4 - by.joint.sum()) / 6.
    rows = []
    for k in PRIMARY+["vascular_rr","joint"]:
        within = float(by[k].var(ddof=1).mean())
        observed = float(by[k].mean().var(ddof=1))
        raw = observed - within/4.
        between = max(0.,raw)
        total = within+between
        rows.append(dict(endpoint=k, clusters=len(by), replicates=4, mean_within_variance=within,
                         untruncated_between=raw, between_variance=between, within_sd=np.sqrt(within),
                         between_sd=np.sqrt(between), within_share=within/total if total else np.nan,
                         clusters_changing_joint=int(mixed.sum()),pairwise_joint_disagreement=pairwise.mean()))
    return pd.DataFrame(rows)


def changes(g, reference, seed, reps=2000):
    """Paired changes for common draws. Keep inter-draw variation separate from median MC error."""
    idx = ["batch","draw"]
    alt = g.set_index(idx).sort_index()
    base = reference.set_index(idx).loc[alt.index]
    for k in ("lam_ref","frailty_shape","dropout","simulation_seed","person_years","safety_n"):
        matches(alt[k],base[k],"paired variant "+k)
    rows = []
    rng = np.random.default_rng(seed)
    ids = rng.integers(len(g),size=(reps,len(g)))
    for k in PRIMARY+["vascular_rr","delta_acs_rate","delta_home_pain_days","delta_attended_pp",
                      "delta_hu_policy_loss_pp","membrane_effect","unbound_umol","red_cell_umol",
                      "hb","hbf","mcv","retic","anc","plt"]:
        diff = (alt[k]-base[k]).to_numpy()
        low,median,high = np.quantile(diff,[.025,.5,.975])
        mc = np.median(diff[ids],axis=1)
        mcl,mch = np.quantile(mc,[.025,.975])
        rows.append(dict(endpoint=k, n=len(g), median_change=median, draw_p025=low, draw_p975=high,
                         median_mc_low=mcl,median_mc_high=mch, mean_change=diff.mean(),
                         median_abs_change=np.median(np.abs(diff)), max_abs_change=np.max(np.abs(diff))))
    gain = int((alt.joint & ~base.joint).sum())
    loss = int((~alt.joint & base.joint).sum())
    delta = (alt.joint.astype(int)-base.joint.astype(int)).to_numpy()
    lb,ub = np.quantile(delta[ids].mean(axis=1),[.025,.975])
    return rows, dict(joint_gains=gain,joint_losses=loss,delta_joint_pp=100*delta.mean(),
                      delta_joint_mc_lo=100*lb,delta_joint_mc_hi=100*ub)
