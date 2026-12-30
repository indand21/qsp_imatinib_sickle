"""
Descriptive comparisons with clinical cohorts (proposal pp. 2, 9-10):
  1. Paule (2011) baseline and month 6 HbF% and MCV medians (Table 3)
  2. MSH (Charache 1995) approximate VOC comparison without protocol titration
  3. Odisha Cuttack fixed-dose HU cohort (Sethy 2018; 10 mg/kg/day, exploratory)
  4. Iranian pilot historical observation check (Karimi 2024; 7 adults, >=4 admissions/yr,
     fixed HU 500 mg BID + imatinib 100 mg BID; hospital days excluded per proposal)
  5. IMPACT-SCA (NCT03997903) safety & feasibility benchmark
"""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from . import exposure as EX, vpop as VP, simulate as SIM, scenarios as SC, endpoints


# ---------------------------------------------------------------- 1. Paule PD
def paule_longitudinal_benchmark(p, n_sim=2000, seed=20261231):
    """Descriptive turnover check against Paule et al. (2011), PMC3118100.

    Table 3 gives two baseline and two month 6 medians. Baselines anchor
    the simulation. Figures 3 and 4 show prediction-corrected percentiles.
    We do not infer raw monthly medians from these figures.

    Replicate n_sim cohorts using each reported sample size. Intervals are
    conditional on the assumed baseline spreads, 20 mg/kg daily HU, fixed
    population parameters and random availability of month 6 measurements.
    K_in is set by individual pretreatment equilibrium. The cross-biomarker
    change covariates and dose adjustments are omitted. This separate turnover
    calculation reuses the source of the PD parameters and cannot independently
    validate the trial simulator.
    """
    if n_sim < 1:
        raise ValueError("At least one replicate cohort is required")
    rng = np.random.default_rng(seed)
    # Marker, baseline median, baseline n, month 6 median, month 6 n (Table 3).
    refs = (("HbF (%)", 6.3, 65, 15.7, 46), ("MCV (fL)", 90.0, 74, 111.0, 55))
    rows = []
    for marker, start, n0, end, n6 in refs:
        size = (n_sim, n0)
        # Sample two correlated random effects for each subject (Tables 4-5).
        z1, z2 = rng.standard_normal((2, *size))
        if marker == "HbF (%)":
            baseline = np.clip(rng.lognormal(np.log(start), 0.55, size), 1.0, 25.0)
            kout = p["paule.hbf_kout"] * np.exp(0.486 * z1)
            rho = 0.892
            eta = rho * z1 + np.sqrt(1.0 - rho**2) * z2
            inhibition = expit(logit(p["paule.hbf_imax"]) + 1.44 * eta)
            residual_sd = 0.142
        else:
            baseline = np.clip(rng.normal(start, 8.5, size), 70.0, 112.0)
            kout = p["paule.mcv_kout"] * np.exp(0.186 * z1)
            rho = -0.95
            eta = rho * z1 + np.sqrt(1.0 - rho**2) * z2
            beta = p["paule.mcv_beta"] * np.exp(0.457 * eta)
            wt = np.clip(rng.lognormal(np.log(60.0), 0.18, size), 42.0, 110.0)
            dose = np.clip(20.0 * wt, 500.0, 2000.0)
            cavg = EX.hu_cavg(dose, wt, None, p, cl_eta=rng.lognormal(0.0, 0.29, size),
                              pk_model="paule")
            inhibition = np.clip(beta * cavg ** p["paule.mcv_gamma"], 0.0, 0.45)
            residual_sd = 0.036

        # Exact untreated-equilibrium turnover solution at month 6.
        x = kout * (1.0 - inhibition) * 182.625
        decay = np.divide(-np.expm1(-x), x, out=np.ones_like(x), where=x != 0)
        follow_up = baseline * (1.0 + inhibition * kout * 182.625 * decay)
        # Subjects are exchangeable, so taking the first n6 models random follow-up.
        for month, ref, n, values in ((0, start, n0, baseline), (6, end, n6, follow_up[:, :n6])):
            simulated = values * (1.0 + rng.normal(0.0, residual_sd, values.shape))
            # Bound observations from the unbounded turnover/error approximation.
            simulated = np.clip(simulated, 0.0, 100.0 if marker == "HbF (%)" else np.inf)
            medians = np.median(simulated, axis=1)
            lo, med, hi = np.percentile(medians, [5.0, 50.0, 95.0])
            rows.append(dict(
                biomarker=marker, month=month, observed_ref=ref, observed_n=n,
                pred_median=float(med), pi90_lo=float(lo), pi90_hi=float(hi),
                within_pi90=bool(lo <= ref <= hi) if month else None,
                role="descriptive follow-up" if month else "baseline input",
                source="S02, Paule 2011 Table 3 (PMC3118100)",
                n_replicates=n_sim, interval_target="cohort median",
            ))
    df = pd.DataFrame(rows).sort_values("month", kind="stable").reset_index(drop=True)
    df["within_pi90"] = df["within_pi90"].astype("boolean")
    return df, float(df["within_pi90"].mean())


# ---------------------------------------------------------------- 2. MSH comparison
def msh_holdout_benchmark(p, lam_ref_sustain, frailty_shape, n_sim=1500, seed=20261232,
                          *, titrate=False, hbss_only=False):
    """Approximate VOC comparison with MSH (Charache et al., 1995).

    The paired simulation applies the >=3 prior crises screen and 91 weeks
    of follow-up. HU starts at 15 mg/kg/day with safety interruptions and
    reductions. MSH allowed 5 mg/kg/day increases every 12 weeks to a maximum
    of 35 mg/kg/day (https://biolincc.nhlbi.nih.gov/studies/MSH/).
    The simulation omits those increases, assumes a transfer from SUSTAIN,
    and uses study-specific hematology assumptions. ACS probability also
    draws on MSH. Agreement with the VOC medians is descriptive.
    """
    rng = np.random.default_rng(seed)
    p_msh = dict(p)
    p_msh["des.dropout"] = 0.12     # Assumed probability over 91 weeks.

    # Untreated MSH baseline marginals (Charache 1995 baseline HbF ~5.1%, Hb ~8.5, MCV ~89, ANC ~6.8)
    msh_marg = {
        "age":   ("norm",    30.0,  8.5,  18.0,  50.0),
        "hbf":   ("lognorm",  5.1,  0.55,  1.0,  18.0),
        "hb":    ("norm",     8.5,  1.15,  5.5,  12.0),
        "mcv":   ("norm",    89.0,  8.5,  70.0, 112.0),
        "anc":   ("lognorm",  6.8,  0.35,  2.2,  18.0),
        "plt":   ("lognorm",400.0,  0.35, 110.0, 850.0),
    }

    # Approximate the shift from treated to untreated using an assumed
    # susceptibility SD of 0.095 and 50% attenuation of the log rate change.
    f_lo, f_hi = p["ery.hbf_low"], p["ery.hbf_high"]
    phi_hu = (0.095 - f_lo) / (f_hi - f_lo)
    phi_un = (0.051 - f_lo) / (f_hi - f_lo)
    s_hu = p["inj.s_base"] * (1.0 - p["inj.hbf_prot"] * phi_hu)
    s_un = p["inj.s_base"] * (1.0 - p["inj.hbf_prot"] * phi_un)
    dS_un = (s_un - s_hu) / 0.095
    lam_untreated = lam_ref_sustain * float(np.exp(p["ev.beta_S"] * dS_un * 0.5))

    pop = VP.build_population(n_sim, p_msh, lam_untreated, frailty_shape, rng,
                              min_prior_voc=3, marginal_overrides=msh_marg, hbss_only=hbss_only)
    weeks = 91   # 21 months mean MSH follow-up
    streams = SIM.make_streams(n_sim, weeks * 7, np.random.default_rng(seed + 1),
                               extended=p_msh.get("voc_model") == "marked")

    # Untreated steady-state baseline (hu_mgkg = 0 at t=0)
    b_pbo = SIM.baseline(pop, p_msh, hu_mgkg=0.0)
    tab0 = SIM.exposure_tables(pop, p_msh, 0.0, 24.0)

    # Paired untreated initial states and MSH starting dose, without escalation.
    b_hu = SIM.initiate_hu(pop, p_msh, b_pbo, 15.0 * pop["wt"])
    if "ery.hu_induction" not in p_msh:
        # Historical study-specific assumptions about F-cell induction.
        b_hu["fmax_i"] = np.clip(0.32 * rng.lognormal(0.0, 0.30, n_sim), 0.10, 0.65)
        b_hu["F_basal"] = b_pbo["init"]["F"].copy() * 0.50

    # Assumed SD floors differ from the main trial (0.05 and 0.02).
    s0, _ = SIM.susceptibility(b_pbo, b_pbo["init"]["R_low"], b_pbo["init"]["R_high"])
    hb0 = b_pbo["init"]["R_low"] + b_pbo["init"]["R_high"]
    d0 = (b_pbo["init"]["D_low"] * b_pbo["init"]["R_low"]
          + b_pbo["init"]["D_high"] * b_pbo["init"]["R_high"]) / hb0
    bstats = {"s_mean": s0.copy(), "d_mean": d0.copy(),
              "s_sd": max(float(s0.std()), 0.12), "d_sd": max(float(d0.std()), 0.045)}

    r_pbo = SIM.simulate_arm(pop, p_msh, b_pbo, tab0, streams, weeks=weeks, baseline_stats=bstats)
    p_hu = {**p_msh, "hu_protocol": "msh"} if titrate else p_msh
    r_hu = SIM.simulate_arm(pop, p_hu, b_hu, tab0, streams, weeks=weeks, baseline_stats=bstats)

    rate_pbo_i = r_pbo["events"] / r_pbo["person_years"]
    rate_hu_i = r_hu["events"] / r_hu["person_years"]
    med_pbo = float(np.median(rate_pbo_i))
    med_hu = float(np.median(rate_hu_i))
    mean_pbo = float(r_pbo["events"].sum() / r_pbo["person_years"].sum())
    mean_hu = float(r_hu["events"].sum() / r_hu["person_years"].sum())

    # Respect individual follow-up when estimating the median time to first VOC.
    ttf_pbo = endpoints.first_event(r_pbo, "first_voc_day")[1] / 30.4375
    ttf_hu = endpoints.first_event(r_hu, "first_voc_day")[1] / 30.4375
    acs_pbo = 100.0 * float((r_pbo["acs_events"] > 0).mean())
    acs_hu = 100.0 * float((r_hu["acs_events"] > 0).mean())

    err_pbo = abs(med_pbo / p["ev.msh_ctrl"] - 1.0)
    err_hu = abs(med_hu / p["ev.msh_hu"] - 1.0)
    rr_med = med_hu / max(med_pbo, 1e-9)
    rr_obs = p["ev.msh_hu"] / p["ev.msh_ctrl"]
    no_dose = np.full(n_sim, np.nan)
    final_dose = r_hu.get("final_hu_mgkg", no_dose)

    return dict(
        design=("Protocol-based MSH titration approximation" if titrate
                else "Approximate MSH comparison, 15 mg/kg/day starting HU without escalation"),
        protocol_titration=titrate, hbss_only=hbss_only,
        n_sim=n_sim, weeks=weeks,
        median_placebo=med_pbo, observed_placebo=p["ev.msh_ctrl"], err_placebo_pct=100.0 * err_pbo,
        median_hu=med_hu, observed_hu=p["ev.msh_hu"], err_hu_pct=100.0 * err_hu,
        mean_placebo=mean_pbo, mean_hu=mean_hu,
        rate_ratio_median=rr_med, observed_rr=rr_obs,
        rate_ratio_mean=mean_hu / max(mean_pbo, 1e-9),
        ttf_placebo_mo=ttf_pbo, observed_ttf_pbo_mo=1.5,
        ttf_hu_mo=ttf_hu, observed_ttf_hu_mo=3.0,
        tt2_placebo_mo=endpoints.first_event(r_pbo, "second_voc_day")[1] / 30.4375,
        tt2_hu_mo=endpoints.first_event(r_hu, "second_voc_day")[1] / 30.4375,
        obs_tt2_placebo_mo=4.6, obs_tt2_hu_mo=8.8,
        placebo_q1=float(np.percentile(rate_pbo_i, 25)), placebo_q3=float(np.percentile(rate_pbo_i, 75)),
        hu_q1=float(np.percentile(rate_hu_i, 25)), hu_q3=float(np.percentile(rate_hu_i, 75)),
        hu_end_dose_median=float(np.median(final_dose[r_hu["completed"]])) if titrate else None,
        hu_end_dose_35_pct=100 * float((final_dose[r_hu["completed"]] >= 35 - 1e-8).mean()) if titrate else None,
        hu_mean_delivered=float(r_hu["mean_delivered_hu_mgkg"].mean()) if titrate else None,
        acs_placebo_pct=acs_pbo, observed_acs_pbo_pct=34.7,
        acs_hu_pct=acs_hu, observed_acs_hu_pct=16.4,
        hbf_end_pbo=float(r_pbo["hbf"].mean()), hbf_end_hu=float(r_hu["hbf"].mean()),
        hb_end_pbo=float(r_pbo["hb"].mean()), hb_end_hu=float(r_hu["hb"].mean()),
        ordering_pass=bool(med_hu < med_pbo),
        placebo_within_25pct=bool(err_pbo <= 0.25),
        hu_within_25pct=bool(err_hu <= 0.25),
        rr_within_25pct=bool(abs(rr_med / rr_obs - 1.0) <= 0.25),
    )


# ---------------------------------------------------------------- 3. Odisha Cohort
def odisha_fixed_dose_benchmark(p, lam_ref_sustain, frailty_shape, n_sim=1280, seed=20261233):
    """Exploratory Cuttack, Odisha fixed-dose HU (10 mg/kg/day) benchmark (Sethy 2018).

    Recreates Sethy et al. (PMC5884988): 128 adult HbSS patients (Arab-Indian haplotype:
    higher baseline HbF ~14-16%, lower baseline MCV ~76.2 fL, Hb ~8.42 g/dL, wt ~52 kg,
    >2 VOCs/year) receiving fixed low-dose HU 10 mg/kg/day for 52 weeks.
    Also simulates adding imatinib 100 mg BID on top of 10 mg/kg/day HU (exploratory).
    """
    rng = np.random.default_rng(seed)
    p_od = dict(p)
    p_od["des.dropout"] = 0.05   # High compliance reported in Sethy 2018 1-year follow-up
    p_od["des.adherence"] = 0.90

    od_marg = {
        "wt":   ("lognorm", 52.0, 0.16, 36.0,  85.0),
        "hbf":  ("lognorm", 15.0, 0.35,  5.0,  28.0),   # Arab-Indian haplotype higher baseline HbF
        "hb":   ("norm",     8.42, 1.05, 5.8,  11.5),   # Sethy 2018 baseline mean 8.42 g/dL
        "mcv":  ("norm",    76.2,  7.5, 62.0,  95.0),   # Sethy 2018 baseline mean 76.20 fL
        "anc":  ("lognorm",  6.2,  0.30, 2.5,  14.0),
        "plt":  ("lognorm",310.0,  0.32,110.0, 650.0),
    }

    pop = VP.build_population(n_sim, p_od, lam_ref_sustain * 0.85, frailty_shape, rng,
                              min_prior_voc=3, marginal_overrides=od_marg)
    pop["genotype"][:] = 0   # 100% confirmed HbSS in Sethy 2018
    streams = SIM.make_streams(n_sim, 364, np.random.default_rng(seed + 1))

    # Fixed 10 mg/kg/day HU initiation from untreated baseline
    b_un = SIM.baseline(pop, p_od, hu_mgkg=0.0)
    b_hu10 = {k: (dict(v) if isinstance(v, dict) else (v.copy() if isinstance(v, np.ndarray) else v))
              for k, v in b_un.items()}
    b_hu10["hu_mgkg"] = np.full(n_sim, p["des.hu_mgkg_odisha"])
    b_hu10["hu_dose"] = p["des.hu_mgkg_odisha"] * pop["wt"]
    b_hu10["cavg_hu0"] = EX.hu_cavg(b_hu10["hu_dose"], pop["wt"], pop["egfr"], p_od, cl_eta=pop["hu_cl_eta"])
    b_hu10["fmax_i"] = np.clip(b_un["init"]["F"] + 0.14, 0.25, 0.85)  # modest +1.5-2.4% HbF gain in Arab-Indian
    b_hu10["F_basal"] = b_un["init"]["F"].copy() * 0.85

    tab0 = SIM.exposure_tables(pop, p_od, 0.0, 24.0)

    r_un = SIM.simulate_arm(pop, p_od, b_un, tab0, streams, weeks=52)
    r_hu10 = SIM.simulate_arm(pop, p_od, b_hu10, tab0, streams, weeks=52)

    # Exploratory add-on imatinib 100 mg BID on stable 10 mg/kg/day HU (combined scenario)
    p_comb, _ = SC.apply_overrides(p_od, SC.SCENARIOS["combined"]["overrides"])
    tab_im = SIM.exposure_tables(pop, p_comb, 100.0, 12.0)
    b_stable10 = SIM.baseline(pop, p_comb, hu_mgkg=p["des.hu_mgkg_odisha"])
    r_ctrl10 = SIM.simulate_arm(pop, p_comb, b_stable10, tab0, streams, weeks=52)
    r_add10 = SIM.simulate_arm(pop, p_comb, b_stable10, tab_im, streams, weeks=52)

    pre_ex = ((pop["anc"] < p["sig.anc"]) | (pop["plt"] < p["sig.plt"])
              | (pop["hb"] < p["sig.hb"])
              | ((pop["retic"] < p["sig.retic"]) & (pop["hb"] < p["sig.hb_for_retic"])))
    inc = ~pre_ex
    rate_ctrl10 = float(r_ctrl10["events"].sum() / r_ctrl10["person_years"].sum())
    rate_add10 = float(r_add10["events"].sum() / r_add10["person_years"].sum())

    return dict(
        label="EXPLORATORY (uncalibrated local cohort)",
        n_simulated=n_sim, hu_dose_mgkg=p["des.hu_mgkg_odisha"],
        baseline_hb=float(pop["hb"].mean()), post_hu10_hb=float(r_hu10["hb"].mean()),
        sethy_hb_change="8.42 -> 9.78 g/dL",
        baseline_mcv=float(pop["mcv"].mean()), post_hu10_mcv=float(r_hu10["mcv"].mean()),
        sethy_mcv_change="76.2 -> 90.8 fL",
        baseline_hbf=float(pop["hbf"].mean()), post_hu10_hbf=float(r_hu10["hbf"].mean()),
        sethy_hbf_change="+1.5 to +2.4% (modest)",
        untreated_voc_rate=float(r_un["events"].sum() / r_un["person_years"].sum()),
        hu10_voc_rate=float(r_hu10["events"].sum() / r_hu10["person_years"].sum()),
        hu10_zero_voc_pct=100.0 * float((r_hu10["events"] == 0).mean()),
        sethy_voc_disappeared_pct=92.0,
        hu10_hematologic_signal_pct=100.0 * endpoints.signal_risk(r_hu10, inc),
        addon_100bid_rr_combined=rate_add10 / max(rate_ctrl10, 1e-9),
        addon_100bid_excess_signal_pp=100.0 * (
            endpoints.signal_risk(r_add10, inc) - endpoints.signal_risk(r_ctrl10, inc)),
    )


# ---------------------------------------------------------------- 4. Iranian Pilot
def iranian_pilot_benchmark(p, lam_ref_sustain, frailty_shape, n_rep=500, seed=20261234):
    """Historical observation check against Karimi et al. (2024) Iranian pilot (n=7).

    Karimi et al. (PMC11451392 Table 2): 7 adults on fixed HU 500 mg BID with >=4
    admissions/year (>4 h stay) added imatinib 100 mg BID for 12 months.
    Reported: 62 admissions before -> 16 admissions during treatment (-74.2%;
    median 11 [4-12] -> 2 [0-5]). Hospital days EXCLUDED per proposal p. 2.

    Resample matched groups of seven from a simulated pool. The no-effect
    scenario retains marrow toxicity, treatment interruptions and recurrent
    event dynamics. These comparisons cannot isolate regression to the mean.
    """
    rng = np.random.default_rng(seed)
    n_pool = 3500
    p_ir = dict(p)
    p_ir["des.dropout"] = 0.0   # All 7 completed 12-month follow-up in Karimi 2024

    # Draw pool and select patients with >=4 prior-year ADMISSIONS (admissions = Binomial(VOC, p_admit))
    pool = VP.build_population(n_pool, p_ir, lam_ref_sustain * 1.4, frailty_shape, rng, min_prior_voc=0)
    lam_adm = pool["lam_ref"] * pool["frailty"] * p_ir["ev.p_admit"]
    prior_adm = rng.poisson(lam_adm)
    # Karimi et al. required >3 prior admissions, with no upper entry limit.
    elig_idx = np.flatnonzero(prior_adm >= 4)
    sub = {k: v[elig_idx] for k, v in pool.items()}
    prior_sub = prior_adm[elig_idx]
    n_sub = elig_idx.size

    if n_sub < 7:
        raise ValueError("Too few eligible patients for the seven-person pilot comparison")
    # Pair the same replicate cohorts and event streams in every scenario.
    cohorts = np.stack([rng.choice(n_sub, size=7, replace=False) for _ in range(n_rep)])
    pre_tot = prior_sub[cohorts].sum(axis=1)
    streams = SIM.make_streams(n_sub, 364, np.random.default_rng(seed + 1))
    observed_decline = 100.0 * (1.0 - 16.0 / 62.0)

    rows = []
    for sname in ("no_effect", "pain_only", "vascular", "combined"):
        ps, _ = SC.apply_overrides(p_ir, SC.SCENARIOS[sname]["overrides"])
        # Fixed 500 mg BID represented by daily mean HU exposure from 1000 mg.
        b = SIM.baseline(sub, ps, hu_mgkg=1000.0 / sub["wt"])
        tab_im = SIM.exposure_tables(sub, ps, 100.0, 12.0)
        res = SIM.simulate_arm(sub, ps, b, tab_im, streams, weeks=52)
        post_adm = res["admissions"]

        post_tot = post_adm[cohorts].sum(axis=1)
        pct_dec = 100.0 * (1.0 - post_tot / pre_tot)

        rows.append(dict(
            scenario=sname, scenario_label=SC.SCENARIOS[sname]["label"],
            observed_pre_total=62, observed_post_total=16, observed_decline_pct=observed_decline,
            sim_pre_median=float(np.median(pre_tot)),
            sim_post_median=float(np.median(post_tot)),
            sim_post_p05=float(np.percentile(post_tot, 5.0)),
            sim_post_p95=float(np.percentile(post_tot, 95.0)),
            sim_decline_median_pct=float(np.median(pct_dec)),
            sim_decline_p05_pct=float(np.percentile(pct_dec, 5.0)),
            sim_decline_p95_pct=float(np.percentile(pct_dec, 95.0)),
            prob_decline_ge_74pct=float((pct_dec >= observed_decline).mean()),
            note="Hospital days excluded per proposal (Table 2 26.25 vs text 26.5 discrepancy)",
        ))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 5. IMPACT-SCA
def impact_sca_benchmark(p, pop, seed=20261235):
    """Safety & feasibility comparison with US IMPACT-SCA (NCT03997903, posted 2026-01-29).

    IMPACT-SCA enrolled 3 HbSS adults at 340 mg/m2/day (max 600 mg/day QD x 6 mo):
      - 1/3 completed; 4 VOCs, 1 ACS, 5 hospitalizations (not annualizable)
      - SAEs in 2/3; anemia in 2/3, neutropenia in 1/3; 0/3 paired Band 3
    Simulates 600 mg QD x 26 weeks in the model to compare predicted hematologic toxicity.
    """
    n = pop["wt"].size
    streams = SIM.make_streams(n, 26 * 7, np.random.default_rng(seed))
    b = SIM.baseline(pop, p, p["des.hu_mgkg"])
    tab600 = SIM.exposure_tables(pop, p, 600.0, 24.0)
    res = SIM.simulate_arm(pop, p, b, tab600, streams, weeks=26)
    return dict(
        registry_id="NCT03997903",
        treated_n=3, healthy_controls_n=4, completed_n=1,
        observed_vocs=4, observed_acs=1, observed_hospitalizations=5,
        observed_sae_patients=2, observed_anemia_patients=2, observed_neutropenia_patients=1,
        observed_paired_band3_evaluable=0,
        model_600mg_26wk_signal_pct=100.0 * float(res["signal"].mean()),
        model_600mg_26wk_anc_sig_pct=100.0 * float(res["sig_anc"].mean()),
        model_600mg_26wk_hb_drop2_pct=100.0 * float(res["sig_hb_drop"].mean()),
        model_600mg_26wk_unbound_umol=float(res["u_mean"].mean()),
        note="Follow-up does not support annualization; no zero imputation for missing assays",
    )
