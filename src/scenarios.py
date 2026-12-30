"""
Mechanism scenarios, paired trial arms, and prespecified stress tests
(proposal tables pp. 3, 7, 11, 13).

Structural scenarios are deliberately unweighted and never averaged.
"""

SCENARIOS = {
    "no_effect": dict(
        label="No effect",
        note="Neither injury nor care seeking responds to imatinib. "
             "Tests regression to the mean, toxicity and missed doses.",
        overrides={"mem.emax": 0.0, "ev.pain_effect": 0.0},
    ),
    "biomarker_only": dict(
        label="Biomarker only",
        note="Red-cell injury improves, with no change in event risk or pain (senicapoc case).",
        overrides={"ev.beta_S": 0.0, "ev.beta_D": 0.0, "ev.pain_effect": 0.0},
    ),
    "pain_only": dict(
        label="Pain only",
        note="The probability of a medical encounter falls at unchanged latent episode intensity.",
        overrides={"mem.emax": 0.0, "ev.beta_S": 0.0, "ev.beta_D": 0.0,
                   "ev.pain_effect": 0.60},
    ),
    "vascular": dict(
        label="Vascular effect",
        note="Red-cell changes reduce event intensity, with stable care seeking.",
        overrides={"ev.pain_effect": 0.0},
    ),
    "combined": dict(
        label="Combined",
        note="Both processes change. Worsening is allowed when hydroxyurea is held.",
        overrides={"ev.pain_effect": 0.35},
    ),
}

ARMS = {
    "control":        dict(label="Control",    dose_mg=0.0,   tau_h=24.0),
    "lower_exposure": dict(label="100 mg od",  dose_mg=100.0, tau_h=24.0),
    "primary_addon":  dict(label="100 mg bid", dose_mg=100.0, tau_h=12.0),
    "schedule_test":  dict(label="200 mg od",  dose_mg=200.0, tau_h=24.0),
}

# Comprehensive prespecified stress tests covering every domain in proposal pp. 3-13
STRESS = {
    "exposure": {
        "im_cl x0.5":               {"__scale_im_cl": 0.5},
        "im_cl x2":                 {"__scale_im_cl": 2.0},
        "fu x0.5":                  {"im.fu": 0.025},
        "fu x2":                    {"im.fu": 0.10},
        "K x0.33 (K=1)":            {"rbc.K": 1.0},
        "K x3 (K=9)":               {"rbc.K": 9.0},
        "hu_cl -25%":               {"hu.cl": 8.42 * 0.75},
        "hu_cl +25%":               {"hu.cl": 8.42 * 1.25},
        "Haouala AGP binding":      {"im_bind_model": "haouala"},
        "No AGP double-count CLu":  {"im_bind_model": "constant_clu"},
        "Active metab CGP74588":    {"im.met_frac": 0.15},
        "CYP3A inhibitor (+40%)":   {"im.cyp3a_scale": 0.714},
        "CYP3A inducer (-74%)":     {"im.cyp3a_scale": 3.85},
        "Paule HU PK model":        {"hu_pk_model": "paule"},
    },
    "mechanism": {
        "no membrane effect":       {"mem.emax": 0.0},
        "weak membrane":            {"mem.emax": 0.35},
        "strong membrane":          {"mem.emax": 0.95, "mem.ec50": 0.5},
        "event slope null":         {"ev.beta_S": 0.0, "ev.beta_D": 0.0},
        "event slope strong":       {"ev.beta_S": 0.80, "ev.beta_D": 0.64},
        "event slope harmful":      {"ev.beta_S": -0.30, "ev.beta_D": -0.24},
        "zero injury resolution":   {"inj.kl": 0.0},
        "homogeneous HbF":          {"hbf_dist": "homogeneous"},
        "imatinib +15% HbF":        {"ery.im_hbf_effect": 0.15},
        "imatinib -15% HbF":        {"ery.im_hbf_effect": -0.15},
    },
    "marrow": {
        "no imatinib suppression":  {"anc.slope_im_mult": 0.0, "plt.slope_im_mult": 0.0,
                                     "ery.slope_im_mult": 0.0},
        "potentiated (omega=1)":    {"marrow.omega": 1.0},
        "attenuated (omega=-0.4)":  {"marrow.omega": -0.4},
        "double imatinib slope":    {"anc.slope_im_mult": 2.0, "plt.slope_im_mult": 2.0,
                                     "ery.slope_im_mult": 2.0},
        "shared precursor pool":    {"marrow.shared_pool": 0.5},
        "policy: keep imatinib on": {"policy": "hold_hu_only"},
        "policy: resume both":      {"policy": "resume_both"},
        "monitoring: biweekly":     {"monitoring": "biweekly"},
        "monitoring: monthly":      {"monitoring": "monthly"},
    },
    "adherence_and_design": {
        "60% adherence":            {"des.adherence": 0.60},
        "100% adherence":           {"des.adherence": 1.00},
        "high clustering (0.96)":   {"des.adh_stick": 0.96},
        "preferential AE stop":     {"des.inf_drop_tox": 0.40},
        "informative VOC dropout":  {"des.inf_drop_voc": 0.15},
        "refractory 24 h (1 d)":    {"ev.refractory": 1.0},
        "refractory 96 h (4 d)":    {"ev.refractory": 4.0},
    },
}


def apply_overrides(base, overrides):
    p = dict(base)
    scale_cl = 1.0
    for k, v in overrides.items():
        if k == "__scale_im_cl":
            scale_cl *= v
        else:
            p[k] = v
    return p, scale_cl
