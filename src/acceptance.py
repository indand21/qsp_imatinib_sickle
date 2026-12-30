"""
Computational checks against the proposal's acceptance criteria.

Tests cover:
  1. Code verification (positivity, equilibrium, zero-dose identity, dt adequacy,
     marrow stress non-degeneracy)
  2. PK reproduction (Pressiat 2021 normal/CKD/hyperfiltration AUCs, Paule 2011 PK,
     Widmer 2006 imatinib illustrative values & AUC24, Haouala 2013 AGP binding)
  3. Biological checks (Paule 2011 descriptive medians and an unavailable
     longitudinal gate, Quinn 2016 RBC survival, HU withdrawal and escalation)
  4. External outcomes (MSH numeric comparisons without protocol titration)

The status field distinguishes unavailable evidence from a failed test.
Both block a positive conclusion.
"""
import numpy as np
from . import exposure as EX, simulate as SIM, scenarios as SC, benchmarks as BM


def code_verification(pop, p, streams):
    rows = []
    b = SIM.baseline(pop, p, p["des.hu_mgkg"])
    tab0 = SIM.exposure_tables(pop, p, 0.0, 24.0)
    ctrl = SIM.simulate_arm(pop, p, b, tab0, streams, record_weekly=True)

    neg = min(ctrl["anc"].min(), ctrl["plt"].min(), ctrl["hb"].min(),
              ctrl["retic"].min(), ctrl["mcv"].min())
    rows.append(dict(test="code: final circulating counts, Hb and MCV",
                     criterion="minimum measured state > 0 at week 52",
                     obtained=f"minimum {neg:.3f}", passed=bool(neg > 0)))

    w = ctrl["weekly"]
    drift = {k: abs(w[-1][k] / w[0][k] - 1.0) for k in ("hb", "hbf", "anc", "plt", "mcv")}
    worst = max(drift, key=drift.get)
    rows.append(dict(test="code: stable habitual equilibrium",
                     criterion="absolute week 1 to week 52 drift < 5% on Hb, HbF, ANC, Plt, MCV",
                     obtained=f"worst {worst} {100*drift[worst]:+.2f}%",
                     passed=bool(drift[worst] < 0.05)))

    zero = SIM.simulate_arm(pop, p, b, SIM.exposure_tables(pop, p, 0.0, 12.0), streams)
    same = (np.array_equal(zero["events"], ctrl["events"])
            and np.array_equal(zero["signal"], ctrl["signal"])
            and np.allclose(zero["hb"], ctrl["hb"], rtol=0, atol=0))
    rows.append(dict(test="code: paired arms equal at zero add-on exposure",
                     criterion="identical events, signals and hemoglobin",
                     obtained="identical" if same else "DIFFER", passed=bool(same)))

    p2 = dict(p); p2["des.dt"] = p["des.dt"] / 2.0
    fine = SIM.simulate_arm(pop, p2, SIM.baseline(pop, p2, p2["des.hu_mgkg"]), tab0, streams)
    dhb = abs(fine["hb"].mean() / ctrl["hb"].mean() - 1.0)
    rows.append(dict(test="code: integration step adequate",
                     criterion="halving dt moves mean hemoglobin < 1%",
                     obtained=f"{100*dhb:.3f}%", passed=bool(dhb < 0.01)))

    # Regression check for the marrow stress-test override bug
    tab_im = SIM.exposure_tables(pop, p, 100.0, 12.0)
    p_no, _ = SC.apply_overrides(p, SC.STRESS["marrow"]["no imatinib suppression"])
    p_2x, _ = SC.apply_overrides(p, SC.STRESS["marrow"]["double imatinib slope"])
    r_no = SIM.simulate_arm(pop, p_no, SIM.baseline(pop, p_no, p["des.hu_mgkg"]), tab_im, streams)
    r_2x = SIM.simulate_arm(pop, p_2x, SIM.baseline(pop, p_2x, p["des.hu_mgkg"]), tab_im, streams)
    ok_mar = bool(r_no["anc"].mean() > r_2x["anc"].mean() + 0.2)
    rows.append(dict(test="code: marrow stress overrides active",
                     criterion="ANC(no_im_supp) > ANC(2x_im_slope) + 0.2",
                     obtained=f"{r_no['anc'].mean():.2f} vs {r_2x['anc'].mean():.2f}",
                     passed=ok_mar))
    return rows, b, ctrl


def pk_reproduction(p):
    rows = []
    # 1. Proposal illustrative imatinib steady-state values (Widmer 2006 / Gleevec USPI)
    cavg = 200.0 / (p["im.cl"] * 24.0)
    umol = cavg * 1000.0 / p["im.mw"]
    for name, got, ref in (("mean total mg/L", cavg, 0.583),
                           ("mean total umol/L", umol, 1.18),
                           ("mean unbound umol/L", umol * 0.05, 0.059)):
        err = abs(got / ref - 1.0)
        rows.append(dict(test=f"PK: imatinib 200 mg/day {name}",
                         criterion="within 10% of proposal illustrative value",
                         obtained=f"{got:.4f} vs {ref}", passed=bool(err < 0.10)))

    # 2. Widmer 1-compartment AUC24 integration
    cl = np.array([p["im.cl"]]); v = np.array([p["im.v"]])
    for label, dose, tau in (("100 mg bid", 100.0, 12.0), ("200 mg od", 200.0, 24.0)):
        c, t = EX.im_steady_state_profile(dose, tau, cl, v, p["im.ka"], n=4000)
        auc24 = float(np.trapezoid(c[0], t) * (24.0 / tau))
        ref = 200.0 / p["im.cl"]
        err = abs(auc24 / ref - 1.0)
        rows.append(dict(test=f"PK: imatinib AUC24 {label}",
                         criterion="within 10% of dose/CL",
                         obtained=f"{auc24:.3f} vs {ref:.3f} mg*h/L", passed=bool(err < 0.10)))

    # 3. Haouala 2013 nonlinear 1:1 AGP binding reproduction (Kd = 319 ng/mL = 0.646 umol/L)
    # At normal AGP = 0.52 g/L (~12.7 uM) and C_tot = 1.18 uM, fu should be ~5% (0.048-0.055)
    cu_norm = float(EX.im_unbound_haouala(np.array([1.18]), np.array([0.52]), p)[0])
    fu_norm = cu_norm / 1.18
    rows.append(dict(test="PK: Haouala 2013 AGP binding (normal AGP 0.52 g/L)",
                     criterion="unbound fraction within [0.040, 0.060] (~5%)",
                     obtained=f"fu={fu_norm:.4f} (Cu={cu_norm:.4f} uM)",
                     passed=bool(0.040 <= fu_norm <= 0.060)))

    # 4. Pressiat 2021 HU 2-compartment AUC across renal strata (61 kg mean adult, 1000 mg)
    for label, egfr, ref_auc in (
        ("normal renal (eGFR 112)", 112.0, 136.0),
        ("moderate CKD (eGFR 47)",   47.0, 228.0),
        ("hyperfiltration (eGFR 138)", 138.0, 107.0),
    ):
        t, c = EX.hu_two_compartment(1000.0, 24.0, 61.0, egfr, p, pk_model="pressiat")
        auc = float(np.trapezoid(c, t))
        err = abs(auc / ref_auc - 1.0)
        rows.append(dict(test=f"PK: Pressiat HU 1000 mg AUC {label}",
                         criterion="within 10% of Pressiat 2021 simulated AUC",
                         obtained=f"{auc:.1f} vs {ref_auc:.1f} mg*h/L ({100*(auc/ref_auc-1):+.1f}%)",
                         passed=bool(err < 0.10)))

    # 5. Paule 2011 alternative 2-compartment HU PK (70 kg, 1000 mg -> AUC = 1000/11.6 = 86.2 mg*h/L)
    t_p, c_p = EX.hu_two_compartment(1000.0, 24.0, 70.0, 112.0, p, pk_model="paule")
    auc_p = float(np.trapezoid(c_p, t_p))
    ref_p = 1000.0 / p["hu_paule.cl"]
    err_p = abs(auc_p / ref_p - 1.0)
    rows.append(dict(test="PK: Paule 2011 HU 1000 mg AUC (70 kg)",
                     criterion="within 10% of dose/CL (86.2 mg*h/L)",
                     obtained=f"{auc_p:.1f} vs {ref_p:.1f} mg*h/L",
                     passed=bool(err_p < 0.10)))
    return rows


def baseline_rbc_lifespan(b):
    """Mean lifetime in days for newly produced cells per virtual subject.

    At equilibrium, total Hb mass divided by daily production equals mean
    lifetime weighted by *production* shares. Weighting by circulating shares
    would count survival enrichment of long-lived cells twice. This uses
    hemoglobin mass as a proxy for cell number as in the turnover equations.
    """
    return (b["init"]["R_low"] + b["init"]["R_high"]) / b["B_base"]


def survival_diagnostics(pop, b):
    """Post-hoc structural checks, separate from the prespecified mean gate.

    Report Pearson correlations using the sampled laboratory covariates.
    The comparator contains 13 labeling studies in 11 people with HbSS.
    Reference values are descriptive and were used in model development.
    """
    import pandas as pd
    life = baseline_rbc_lifespan(b)
    rows = []
    for label, selected in (("all", np.ones(len(life), bool)), ("HbSS", pop["genotype"] == 0)):
        if selected.sum() < 3:
            continue
        t = life[selected]
        for k, actual, ref in (
            ("mean_days", t.mean(), 31.9),
            ("sd_days", t.std(ddof=1), 12.0),
            ("r_hbf", np.corrcoef(t, pop["hbf"][selected])[0, 1], .61),
            ("r_retic", np.corrcoef(t, pop["retic"][selected])[0, 1], -.84),
        ):
            rows.append(dict(group=label, n=len(t), statistic=k, model=actual, quinn=ref,
                             source="S11, Quinn 2016, PMC5118160"))
    return pd.DataFrame(rows)


def biological_checks(pop, p, streams, b, ctrl):
    rows = []
    paule_df, _ = BM.paule_longitudinal_benchmark(p)
    follow_up = paule_df.loc[paule_df["role"] == "descriptive follow-up", "within_pi90"]
    rows.append(dict(test="biology: independent longitudinal HbF & MCV trajectories",
                     criterion=">=80% of >=10 independent points within 90% predictive intervals",
                     obtained=(f"Paule Table 3 has 2 baseline inputs and {len(follow_up)} month 6 "
                               f"medians ({int(follow_up.sum())} inside cohort median intervals). "
                               "The same study supplied PD parameters."),
                     passed=False, status="NOT EVALUABLE"))

    # Quinn et al. (2016), PMID 27648808, measured survival in 11 HbSS patients.
    # The acceptance band is specified by the project, distinct from their range.
    lifespans = baseline_rbc_lifespan(b)
    mean_lifespan = float(lifespans.mean())
    rows.append(dict(test="biology: baseline RBC lifespan (Quinn 2016 calibration)",
                     criterion="project mean target [25, 45] d",
                     obtained=(f"mean {mean_lifespan:.1f} d, SD {lifespans.std():.1f} d "
                               "(study mean 31.9 d, SD 12.0 d, range 14.1-53.6 d)"),
                     passed=bool(25.0 <= mean_lifespan <= 45.0)))

    # 3. Directional HU withdrawal and dose-escalation checks
    tab0 = SIM.exposure_tables(pop, p, 0.0, 24.0)
    b_off = SIM.baseline(pop, p, p["des.hu_mgkg"])
    b_off["cavg_hu0"] = b_off["cavg_hu0"] * 0.0
    off = SIM.simulate_arm(pop, p, b_off, tab0, streams)

    b_hi = SIM.baseline(pop, p, p["des.hu_mgkg"])
    b_hi["cavg_hu0"] = b_hi["cavg_hu0"] * 1.5
    hi = SIM.simulate_arm(pop, p, b_hi, tab0, streams)

    for name, crit, got, ok in (
        ("biology: HbF falls when HU is withdrawn", "HbF lower off treatment",
         f"{ctrl['hbf'].mean():.2f}% -> {off['hbf'].mean():.2f}%",
         off["hbf"].mean() < ctrl["hbf"].mean()),
        ("biology: MCV falls when HU is withdrawn", "MCV lower off treatment",
         f"{ctrl['mcv'].mean():.1f} -> {off['mcv'].mean():.1f} fL",
         off["mcv"].mean() < ctrl["mcv"].mean()),
        ("biology: neutrophils rise when HU is withdrawn", "ANC higher off treatment",
         f"{ctrl['anc'].mean():.2f} -> {off['anc'].mean():.2f}",
         off["anc"].mean() > ctrl["anc"].mean()),
        ("biology: membrane injury rises when HU is withdrawn", "D higher off treatment",
         f"{ctrl['d_bar'].mean():.4f} -> {off['d_bar'].mean():.4f}",
         off["d_bar"].mean() > ctrl["d_bar"].mean()),
        ("biology: higher HU dose raises HbF", "HbF higher at 1.5x dose",
         f"{ctrl['hbf'].mean():.2f}% -> {hi['hbf'].mean():.2f}%",
         hi["hbf"].mean() > ctrl["hbf"].mean()),
        ("biology: higher HU dose lowers ANC", "ANC lower at 1.5x dose",
         f"{ctrl['anc'].mean():.2f} -> {hi['anc'].mean():.2f}",
         hi["anc"].mean() < ctrl["anc"].mean()),
    ):
        rows.append(dict(test=name, criterion=crit, obtained=got, passed=bool(ok)))
    return rows, paule_df


def external_outcomes(p, lam_ref, frailty_shape):
    """Assess MSH numerical tolerances under the simplified dosing schedule."""
    msh = BM.msh_holdout_benchmark(p, lam_ref, frailty_shape)
    rows = [
        dict(test="external: approximate MSH arm ordering (HU starts at 15 mg/kg/day, no escalation)",
             criterion="HU median rate < placebo median rate",
             obtained=f"{msh['median_hu']:.2f} vs {msh['median_placebo']:.2f} crises/yr",
             passed=bool(msh["ordering_pass"])),
        dict(test="external: approximate MSH placebo-arm median",
             criterion="within 25% of published 4.50 crises/yr",
             obtained=f"{msh['median_placebo']:.2f} vs 4.50 ({msh['err_placebo_pct']:.1f}% err)",
             passed=bool(msh["placebo_within_25pct"])),
        dict(test="external: approximate MSH HU-arm median",
             criterion="within 25% of published 2.50 crises/yr",
             obtained=f"{msh['median_hu']:.2f} vs 2.50 ({msh['err_hu_pct']:.1f}% err)",
             passed=bool(msh["hu_within_25pct"])),
        dict(test="external: approximate MSH ratio of medians",
             criterion="within 25% of 0.556 (2.50/4.50)",
             obtained=f"{msh['rate_ratio_median']:.3f} vs 0.556",
             passed=bool(msh["rr_within_25pct"])),
    ]
    return rows, msh


def run_all(pop, p, streams, lam_ref, frailty_shape):
    # Numerical and mechanistic tests require the same complete cohort at
    # both assessments. The trial analyses separately simulate attrition.
    full = {**p, "des.dropout": 0.}
    rows, b, ctrl = code_verification(pop, full, streams)
    rows += pk_reproduction(p)
    bio, paule_df = biological_checks(pop, full, streams, b, ctrl)
    rows += bio
    ext, msh = external_outcomes(p, lam_ref, frailty_shape)
    rows += ext
    for row in rows:
        row.setdefault("status", "PASS" if row["passed"] else "FAIL")
    return rows, msh, paule_df
