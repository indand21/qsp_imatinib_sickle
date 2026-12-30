"""
Parameter register for the imatinib add-on + hydroxyurea SCA QSP model.

Every entry carries explicit provenance and source ID (matching source_register.csv):
  "published"  : attributed to the cited source in the project register
  "derived"    : computed or approximated from reported summaries
  "proposal"   : numerical value stated in Imatinib_Hydroxyurea_SCA_QSP_Proposal.docx
  "label"      : regulatory threshold / rule from US Droxia or Gleevec USPI
  "calibrated" : estimated from published aggregate distributions via MCMC/matching
  "assumption" : design or unidentifiable structural value (varied in priors/stress)

Source IDs on assumptions identify motivation, not direct measurements.
"""

# key -> (value, provenance, source_id, note)
REGISTER = {
    # ---- Hydroxyurea 2-compartment PK: Pressiat 2021 (S01) + adult 2-cpt CPT 2026 (S03) ----
    "hu.cl":          (8.42,   "assumption", "S01/S03", "L/h hybrid clearance at 70 kg and eGFR 112, selected to approximate Pressiat AUCs"),
    "hu.egfr_ref":    (112.0,  "published",  "S01",     "mL/min normal-renal reference eGFR in Pressiat 2021"),
    "hu.egfr_exp":    (0.61,   "assumption", "S01",     "eGFR exponent on HU CL approximating Pressiat renal-stratum AUCs"),
    "hu.v1":          (39.0,   "published",  "S03",     "L/70 kg central apparent volume (adult 2-cpt HU PopPK, PMC13388475)"),
    "hu.q":           (4.4,    "published",  "S03",     "L/h/70 kg^0.75 intercompartmental clearance (PMC13388475)"),
    "hu.v2":          (19.1,   "published",  "S03",     "L/70 kg peripheral apparent volume (PMC13388475)"),
    "hu.ka":          (2.5,    "published",  "S03",     "1/h first-order oral absorption rate constant (PMC13388475)"),
    "hu.iiv_cl":      (0.274,  "published",  "S03",     "CV of log-normal IIV on HU CL/F (27.4%, PMC13388475; Paule: 30%)"),
    "hu.iiv_v1":      (0.423,  "published",  "S03",     "CV of log-normal IIV on HU V1/F (42.3%, PMC13388475; Paule: 35%)"),
    "hu.corr_clv":    (0.71,   "published",  "S02",     "correlation between HU CL and Vc random effects (Paule 2011 Table 2)"),
    "hu.cavg_ref":    (5.2,    "assumption", "S01/S02", "mg/L scaling concentration for HU suppression"),

    # ---- Alternative adult HU PK & PD: Paule et al. 2011 (S02, PMC3118100 Tables 2, 4, 5) ----
    "hu_paule.cl":    (11.6,   "published",  "S02",     "L/h/70 kg Paule 2011 CL/F (IIV 30%)"),
    "hu_paule.vc":    (45.3,   "published",  "S02",     "L/70 kg Paule 2011 Vc/F (IIV 35%)"),
    "hu_paule.ka":    (3.02,   "published",  "S02",     "1/h Paule 2011 oral absorption rate"),
    "hu_paule.kcp":   (0.027,  "published",  "S02",     "1/h Paule 2011 central-to-peripheral rate constant"),
    "hu_paule.kpc":   (0.004,  "published",  "S02",     "1/h Paule 2011 peripheral-to-central rate constant (fixed)"),
    "paule.hbf_kin":  (0.071,  "published",  "S02",     "%/day Paule 2011 HbF production rate (Table 4)"),
    "paule.hbf_kout": (0.013,  "published",  "S02",     "1/day Paule 2011 HbF turnover rate constant (Table 4)"),
    "paule.hbf_imax": (0.569,  "published",  "S02",     "max fractional inhibition of HbF elimination by HU (Table 4)"),
    "paule.mcv_kin":  (3.71,   "published",  "S02",     "fL/day Paule 2011 MCV production rate (Table 5)"),
    "paule.mcv_kout": (0.042,  "published",  "S02",     "1/day Paule 2011 MCV turnover rate constant (Table 5)"),
    "paule.mcv_beta": (0.099,  "published",  "S02",     "(L/mg)^gamma Paule 2011 MCV drug effect scale (Table 5)"),
    "paule.mcv_gamma":(0.19,   "published",  "S02",     "Paule 2011 MCV power exponent (Table 5)"),

    # ---- Imatinib 1-compartment PK & AGP binding: Widmer 2006 (S04), Haouala 2013 (S05), USPI (S06) ----
    "im.cl":          (14.3,   "published",  "S04",     "L/h apparent oral clearance (Widmer 2006; proposal illustrative value)"),
    "im.v":           (347.0,  "published",  "S04",     "L apparent volume of distribution (Widmer 2006; proposal illustrative value)"),
    "im.ka":          (0.61,   "published",  "S04",     "1/h first-order absorption rate constant (Widmer 2006 Table 2, RSE 30%)"),
    "im.mw":          (493.6,  "proposal",   "S06",     "g/mol imatinib free-base molecular weight (PubChem CID 5291)"),
    "im.fu":          (0.05,   "label",      "S06",     "illustrative unbound fraction (~95% bound, Gleevec USPI 12.3)"),
    "im.iiv_cl":      (0.36,   "published",  "S04",     "CV of log-normal IIV on imatinib CL/F (36%, Widmer 2006)"),
    "im.iiv_v":       (0.63,   "published",  "S04",     "CV of log-normal IIV on imatinib V/F (63%, Widmer 2006)"),
    "im.corr_clv":    (0.80,   "published",  "S04",     "correlation of random effects on CL and V (0.80, Widmer 2006)"),
    "im.kd_agp_ngml": (319.0,  "published",  "S05",     "ng/mL apparent Kd for 1:1 nonlinear binding to AGP (Haouala 2013)"),
    "im.agp_mw":      (41000.0,"published",  "S05",     "g/mol molecular weight of human alpha-1-acid glycoprotein"),
    "im.agp_ref":     (0.80,   "assumption", "S04/S05", "g/L reference AGP where power-law fu = im.fu"),
    "im.agp_exp":     (1.0,    "assumption", "S04/S05", "exponent in power-law AGP binding; 0 disables AGP effect on fu"),
    "im.u_ref":       (0.059,  "proposal",   "S06",     "umol/L illustrative steady-state mean unbound imatinib at 200 mg/day"),
    "im.met_frac":    (0.0,    "label",      "S06",     "active metabolite CGP74588 fractional contribution (0 base; 0.15 in USPI 12.3 sensitivity)"),
    "im.cyp3a_scale": (1.0,    "label",      "S06",     "CYP3A4 DDI multiplier on imatinib CL (0.714 ketoconazole; 3.85 rifampin)"),

    # ---- Red-cell partition & Band 3 membrane inhibition (S13, S14) ----
    "rbc.K":          (3.0,    "assumption", "S13/S14", "red-cell:unbound-plasma partition coefficient (unidentifiable; wide prior)"),
    "rbc.ke":         (4.0,    "assumption", "S13",     "1/day red-cell equilibration rate constant"),
    "mem.emax":       (0.80,   "assumption", "S13/S14", "max fractional Band 3 phosphorylation inhibition (wide prior 0-1)"),
    "mem.ec50":       (2.0,    "assumption", "S13/S14", "umol/L intracellular EC50; 5 uM buffer assay is NOT a fitted EC50 (wide prior 0.2-20)"),

    # ---- Erythropoiesis, HbF & RBC survival: Quinn 2016 (S11), Moody 2024 (S12), Paule 2011 (S02), Pandey 2022 (S10) ----
    "ery.hbf_low":    (0.02,   "assumption", "S12",     "HbF fraction in low-HbF erythrocytes"),
    "ery.hbf_high":   (0.30,   "published",  "S12",     "HbF fraction in high-HbF F-cells (30% polymerization protection benchmark, Moody 2024)"),
    "ery.kF":         (0.013,  "assumption", "S02",     "1/day, maps bulk HbF turnover to adaptation in new cell composition"),
    "ery.ec50_hu":    (1.8,    "assumption", "S02/S10", "mg/L average HU concentration for half-max F-cell induction"),
    "ery.k_low":      (0.028,  "assumption", "S10/S11", "1/day baseline loss rate in low-HbF cells"),
    "ery.k_high":     (0.012,  "assumption", "S11/S12", "1/day baseline loss rate in high-HbF cells"),
    "ery.kD":         (0.035,  "assumption", "S11/S13", "1/day additional hemolytic loss per unit membrane injury score D"),
    "ery.gamma":      (0.15,   "assumption", "S10",     "erythroid proliferation feedback exponent on (Hb0/Hb)"),
    "ery.supp_hu":    (0.78,   "assumption", "S10",     "direct erythroid production multiplier at hu.cavg_ref with Hb fixed"),
    "ery.supp_im":    (0.92,   "assumption", "S22/S23", "direct erythroid production multiplier at im.u_ref with Hb fixed"),
    "ery.slope_im_mult": (1.0, "assumption", "S23",     "multiplier on derived erythroid imatinib slope for stress tests"),
    "ery.im_hbf_effect": (0.0, "assumption", "S13",     "direct fractional shift in F* from imatinib (0 base; +/-0.15 stress)"),

    # ---- Band 3 phosphorylation & membrane injury cascade (S13, S14) ----
    "inj.kp":         (1.20,   "assumption", "S13",     "1/day Band 3 phosphorylation rate at unit sickling susceptibility"),
    "inj.kr":         (1.00,   "assumption", "S13",     "1/day Band 3 dephosphorylation rate"),
    "inj.ka":         (0.30,   "assumption", "S13",     "1/day membrane injury accumulation rate"),
    "inj.kl":         (0.25,   "assumption", "S13",     "1/day effective injury loss/resolution rate (0 in no-resolution stress)"),
    "inj.s_base":     (0.70,   "assumption", "S12",     "sickling susceptibility of low-HbF cells in [0, 1]"),
    "inj.hbf_prot":   (0.85,   "assumption", "S12",     "assumed reduction in sickling susceptibility at 30% cellular HbF"),
    "obs.deform_cv":  (0.10,   "assumption", "S13",     "observation CV for oxygen-gradient ektacytometry deformability readout"),
    "obs.mp_cv":      (0.20,   "assumption", "S13/S22", "observation CV for red-cell microparticle readout"),

    # ---- Marrow maturation & feedback: Friberg 2002 (S08), Tsuji 2017 (S09), Paule 2011 (S02), Pandey 2022 (S10) ----
    "anc.mtt":        (125.0,  "published",  "S08",     "h neutrophil mean transit time (Friberg 2002)"),
    "anc.gamma":      (0.17,   "published",  "S08",     "neutrophil feedback exponent (Friberg 2002)"),
    "anc.kcirc":      (2.77,   "published",  "S08",     "1/day circulating neutrophil elimination (t1/2 ~6 h)"),
    "anc.supp_hu":    (0.66,   "derived",    "S10",     "steady-state ANC fraction approximated from pediatric six-month ratio 4.45/6.81"),
    "anc.supp_im":    (0.85,   "assumption", "S06/S23", "further ANC fraction at im.u_ref (unidentifiable; wide prior)"),
    "anc.slope_im_mult": (1.0, "assumption", "S23",     "multiplier on derived ANC imatinib slope for stress tests"),
    "plt.mtt":        (113.0,  "published",  "S09",     "h megakaryocyte/platelet mean transit time (Tsuji 2017; literature 95-170 h)"),
    "plt.gamma":      (0.187,  "published",  "S09",     "platelet feedback exponent (Tsuji 2017; literature 0.14-0.29)"),
    "plt.kcirc":      (0.11,   "published",  "S09",     "1/day circulating platelet elimination (~9 d lifespan)"),
    "plt.supp_hu":    (0.74,   "derived",    "S02",     "steady-state platelet fraction approximated from 316/428, Paule Table 3"),
    "plt.supp_im":    (0.90,   "assumption", "S06/S23", "further platelet fraction at im.u_ref (unidentifiable; wide prior)"),
    "plt.slope_im_mult": (1.0, "assumption", "S23",     "multiplier on derived platelet imatinib slope for stress tests"),
    "marrow.omega":   (0.0,    "assumption", "S23",     "HU-imatinib proliferation interaction: 0 independent, >0 potentiation, <0 attenuation"),
    "marrow.shared_pool": (0.0,"assumption", "S08/S23", "shared stem/progenitor pool coupling weight (0 independent; 0.5 sensitivity)"),

    # ---- Clinical events & healthcare use: SUSTAIN (S16), MSH (S17), CSSCD (S18) ----
    "ev.median":      (3.58,   "proposal",   "S16",     "crises/year, SUSTAIN placebo + HU subgroup median"),
    "ev.q1":          (1.13,   "proposal",   "S16",     "SUSTAIN placebo + HU subgroup lower quartile"),
    "ev.q3":          (6.23,   "proposal",   "S16",     "SUSTAIN placebo + HU subgroup upper quartile"),
    "ev.msh_ctrl":    (4.50,   "proposal",   "S17",     "MSH placebo arm median crises/year (HOLDOUT)"),
    "ev.msh_hu":      (2.50,   "proposal",   "S17",     "MSH hydroxyurea arm median crises/year (HOLDOUT)"),
    "ev.beta_S":      (0.30,   "assumption", "S18",     "log-rate per SD of simulated susceptibility, direction motivated by CSSCD"),
    "ev.beta_D":      (0.24,   "assumption", "S13/S18", "log-rate change per SD membrane injury (0.8 * beta_S base; wide prior)"),
    "ev.p_care":      (0.55,   "assumption", "S16",     "baseline probability a latent sickling event leads to an unscheduled medical encounter"),
    "ev.p_admit":     (0.45,   "assumption", "S16/S21", "probability an attended VOC encounter results in inpatient admission"),
    "ev.p_acs":       (0.07,   "assumption", "S17",     "conditional ACS probability per VOC, distinct from MSH patient incidence"),
    "ev.opioid_prob": (0.85,   "assumption", "S16",     "probability an attended VOC is treated with opioid (remainder parenteral NSAID)"),
    "ev.mort_annual": (0.025,  "assumption", "S16",     "annual mortality hazard, same in both arms"),
    "ev.refractory":  (3.0,    "proposal",   "S16",     "days; merge repeat encounters within 72 h (varied 24-96 h = 1-4 days)"),
    "ev.pain_effect": (0.0,    "assumption", "S15",     "logit reduction in care-seeking via KIT/mast-cell pain pathway"),
    "ev.pain_ec50":   (0.060,  "assumption", "S15",     "umol/L unbound imatinib for half-max mast-cell/KIT pain modulation"),

    # ---- Safety screening & recovery rules: Droxia USPI Table 1 (S07) ----
    "sig.anc":        (2.0,    "label",      "S07",     "10^9/L toxic threshold ANC < 2.0 (Droxia USPI Table 1)"),
    "sig.anc_severe": (1.0,    "proposal",   "S07",     "10^9/L severe neutropenia threshold ANC < 1.0"),
    "sig.plt":        (80.0,   "label",      "S07",     "10^9/L toxic threshold platelets < 80 (Droxia USPI Table 1)"),
    "sig.retic":      (80.0,   "label",      "S07",     "10^9/L toxic threshold reticulocytes < 80 when Hb < 9 g/dL (Droxia USPI)"),
    "sig.hb":         (4.5,    "label",      "S07",     "g/dL toxic threshold Hb < 4.5 (Droxia USPI Table 1)"),
    "sig.hb_drop":    (2.0,    "proposal",   "S07",     "g/dL Hb decline from baseline >= 2.0 secondary safety endpoint"),
    "sig.hb_for_retic":(9.0,   "label",      "S07",     "g/dL Hb threshold below which reticulocyte criterion applies"),
    "rec.anc":        (2.5,    "label",      "S07",     "10^9/L acceptable recovery ANC >= 2.5 (Droxia USPI Table 1)"),
    "rec.plt":        (95.0,   "label",      "S07",     "10^9/L acceptable recovery platelets >= 95 (Droxia USPI Table 1)"),
    "rec.hb":         (5.3,    "label",      "S07",     "g/dL acceptable recovery Hb > 5.3 (Droxia USPI Table 1)"),
    "rec.retic":      (95.0,   "label",      "S07",     "10^9/L acceptable recovery reticulocytes >= 95 (Droxia USPI Table 1)"),
    "rec.hu_step_mgkg":(2.5,   "label",      "S07",     "mg/kg/day HU dose reduction on restart after toxicity (Droxia USPI 2.1)"),
    "assay.cv":       (0.05,   "assumption", "S07",     "CV of scheduled clinical blood-count assays"),

    # ---- Trial design, adherence, dropout, and decision thresholds ----
    "des.weeks":          (52.0,  "proposal",   "S16",  "weeks of paired follow-up"),
    "des.hu_mgkg":        (20.0,  "assumption", "S02",  "mg/kg/day fixed weight-based background dose, no individual dose optimization"),
    "des.hu_mgkg_odisha": (10.0,  "published",  "S20",  "mg/kg/day fixed low-dose HU in Cuttack Odisha cohort (Sethy 2018)"),
    "des.adherence":      (0.80,  "proposal",   "S16",  "baseline fraction of intended doses taken"),
    "des.adh_stick":      (0.90,  "assumption", "S16",  "Markov persistence of daily adherent state (clustered omissions)"),
    "des.dropout":        (0.35,  "calibrated", "S16",  "annual administrative withdrawal fraction (SUSTAIN placebo: 24/65 = 36.9%)"),
    "des.inf_drop_voc":   (0.0,   "assumption", "S16",  "withdrawal log-OR per unit baseline event intensity (stressed >0)"),
    "des.inf_drop_tox":   (0.0,   "assumption", "S22",  "preferential discontinuation probability on hematologic toxicity signal (stressed >0)"),
    "des.dt":             (0.25,  "assumption", "S08",  "days; ODE integration step"),
    "des.target_rr":      (0.75,  "proposal",   "S16",  "provisional benefit target: VOC rate ratio <= 0.75"),
    "des.target_pp":      (5.0,   "proposal",   "S07",  "provisional safety ceiling: excess hematologic signal <= 5 pp"),
}

# Categorical structural switches (non-numeric defaults)
MODES = {
    "hu_pk_model":    "pressiat",          # "pressiat" | "paule"
    "im_bind_model":  "power",             # "power" | "haouala" | "constant_clu"
    "hbf_dist":       "heterogeneous",     # "heterogeneous" | "homogeneous"
    "policy":         "hold_both_stop_im", # "hold_both_stop_im" | "hold_hu_only" | "resume_both"
    "monitoring":     "standard",          # "standard" | "biweekly" | "monthly"
}

P = {k: v[0] for k, v in REGISTER.items()}
PROVENANCE = {k: v[1] for k, v in REGISTER.items()}
SOURCES = {k: v[2] for k, v in REGISTER.items()}
NOTES = {k: v[3] for k, v in REGISTER.items()}


def default_params():
    """Return a mutable copy of numeric parameters plus categorical switches."""
    d = dict(P)
    d.update(MODES)
    return d


def register_table():
    import pandas as pd
    return pd.DataFrame(
        [{"parameter": k, "value": v[0], "provenance": v[1], "source_id": v[2], "note": v[3]}
         for k, v in REGISTER.items()]
    )


def provenance_counts():
    from collections import Counter
    return Counter(PROVENANCE.values())
