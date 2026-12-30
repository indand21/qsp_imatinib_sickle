"""
Vectorized paired-arm QSP trial simulator (NumPy L1-cache-optimized, joblib-ready).

Implements the complete mechanistic model and clinical/safety estimands from
Imatinib_Hydroxyurea_SCA_QSP_Proposal.docx:
  - Two-group (low-/high-HbF) erythrocyte turnover + homogeneous HbF toggle
  - MCV turnover dynamics (Paule 2011)
  - Band 3 phosphorylation & membrane injury cascade (with kl=0 toggle &
    deformability/microparticle observation readouts)
  - Friberg 5-compartment marrow dynamics (ANC, platelets) + erythroid feedback
    + shared-precursor-pool sensitivity
  - Gamma-frailty VOC process, logistic care-seeking (KIT/mast-cell pain),
    admissions, ACS, opioid vs NSAID encounters, home pain days, mortality,
    informative withdrawal, ITT & on-treatment estimands, variable refractory window
  - Scheduled vs daily latent hematologic toxicity detection, nadirs, recovery
    times, severe ANC (<1.0), Hb drop (>=2 g/dL), simultaneous cytopenias, and
    Droxia USPI dose-reduction & interruption policies.
"""
import numpy as np
from . import exposure as EX
from . import derive, msh_policy, voc_observation

S_GRID = (0., 1.)  # binary daily imatinib dosing in the current model

POLICY_MAP = {
    "hold_both_stop_im": 0,   # Primary: interrupt both, restart reduced HU, keep imatinib off
    "hold_hu_only":      1,   # Sensitivity: interrupt HU only, keep imatinib on
    "resume_both":       2,   # Sensitivity: interrupt both, resume both after recovery
}


# ------------------------------------------------------------------ baseline
def baseline(pop, p, hu_mgkg):
    """Individualize each virtual adult so t=0 starts at exact habitual steady state."""
    b = {}
    n = pop["wt"].size
    sl = derive.slopes(p)
    w_sp = float(p.get("marrow.shared_pool", 0.0))
    homog = (p.get("hbf_dist", "heterogeneous") == "homogeneous")

    b["hu_mgkg"] = np.broadcast_to(np.asarray(hu_mgkg, float), (n,)).copy()
    b["hu_dose"] = b["hu_mgkg"] * pop["wt"]
    cl_eta = pop.get("hu_cl_eta", None)
    b["cavg_hu0"] = EX.hu_cavg(b["hu_dose"], pop["wt"], pop["egfr"], p, cl_eta=cl_eta)

    a_adh = float(p["des.adherence"])

    def expect_adh(f):
        return a_adh * f(b["cavg_hu0"]) + (1.0 - a_adh) * f(np.zeros_like(b["cavg_hu0"]))

    # --- cell groups (heterogeneous vs homogeneous HbF at the same mean) ----
    f_lo, f_hi = float(p["ery.hbf_low"]), float(p["ery.hbf_high"])
    hbf0 = np.clip(pop["hbf"] / 100.0, f_lo + 1e-4, f_hi - 1e-4)
    phi_high = np.clip((hbf0 - f_lo) / (f_hi - f_lo), 0.01, 0.95)

    if homog:
        s_u = p["inj.s_base"] * (1.0 - p["inj.hbf_prot"] * phi_high)
        s_low = s_u.copy()
        s_high = s_u.copy()
        k_eff = p["ery.k_low"] * (1.0 - phi_high) + p["ery.k_high"] * phi_high
        k_low_i = k_eff.copy()
        k_high_i = k_eff.copy()
    else:
        s_low = np.full(n, p["inj.s_base"], dtype=np.float64)
        s_high = s_low * (1.0 - p["inj.hbf_prot"])
        k_low_i = np.full(n, p["ery.k_low"], dtype=np.float64)
        k_high_i = np.full(n, p["ery.k_high"], dtype=np.float64)

    b["s_low"], b["s_high"] = s_low, s_high

    kl_init = max(float(p["inj.kl"]), 0.05)

    def ss_PD(s):
        pq = p["inj.kp"] * s
        P = pq / (pq + p["inj.kr"])
        D = p["inj.ka"] * P / (p["inj.ka"] * P + kl_init)
        return P, D

    P_lo0, D_lo0 = ss_PD(s_low)
    P_hi0, D_hi0 = ss_PD(s_high)

    loss_lo = k_low_i + p["ery.kD"] * D_lo0
    loss_hi = k_high_i + p["ery.kD"] * D_hi0
    if p.get("erythroid_model") == "reticulocyte_residence":
        from .erythroid import baseline_loss
        scale, b["retic_tau_days"] = baseline_loss(pop, loss_lo, loss_hi, phi_high, p)
        k_low_i, k_high_i = k_low_i * scale, k_high_i * scale
        b["kD_i"] = p["ery.kD"] * scale
        loss_lo, loss_hi = loss_lo * scale, loss_hi * scale
    b["k_low_i"], b["k_high_i"] = k_low_i, k_high_i
    hb0 = pop["hb"].astype(np.float64)
    R_hi0 = hb0 * phi_high
    R_lo0 = hb0 - R_hi0
    B_hi0 = R_hi0 * loss_hi
    B_lo0 = R_lo0 * loss_lo
    B0 = B_hi0 + B_lo0
    F0 = B_hi0 / B0

    e_hu0 = expect_adh(lambda c: c / (p["ery.ec50_hu"] + c))
    b["fmax_i"] = np.clip(F0 / np.maximum(e_hu0, 1e-6), F0, 0.95)
    # Preserve observed production when the induction term alone saturates.
    b["F_basal"] = np.maximum(F0 - b["fmax_i"] * e_hu0, 0.0)
    if "ery.hu_induction" in p:
        # F* = F_untreated * (1 + induction * E_HU), subject to 0.95 cap.
        b["F_basal"] = F0 / (1 + p["ery.hu_induction"] * e_hu0)
        b["fmax_i"] = b["F_basal"] * p["ery.hu_induction"]

    # MCV baseline equilibrium (Paule 2011 turnover)
    mcv0 = pop["mcv"].astype(np.float64)
    inh_mcv0 = expect_adh(
        lambda c: np.clip(p["paule.mcv_beta"] * np.maximum(c, 0.0) ** p["paule.mcv_gamma"], 0.0, 0.45)
    )
    b["mcv_kin"] = mcv0 * p["paule.mcv_kout"] * (1.0 - inh_mcv0)

    def g_lineages(c):
        g_a = np.exp(-sl["anc.slope_hu"] * c)
        g_p = np.exp(-sl["plt.slope_hu"] * c)
        g_e = np.exp(-sl["ery.slope_hu"] * c)
        if w_sp > 0.0:
            g_sh = (g_a * g_p * g_e) ** (1.0 / 3.0)
            g_a = (1.0 - w_sp) * g_a + w_sp * g_sh
            g_p = (1.0 - w_sp) * g_p + w_sp * g_sh
            g_e = (1.0 - w_sp) * g_e + w_sp * g_sh
        return g_a, g_p, g_e

    g_anc0 = expect_adh(lambda c: g_lineages(c)[0])
    g_plt0 = expect_adh(lambda c: g_lineages(c)[1])
    g_ery0 = expect_adh(lambda c: g_lineages(c)[2])

    b["B0_ref"] = B0 / g_ery0
    b["B_base"] = B0
    b["hb_ref"] = hb0
    b["retic0"] = pop["retic"].astype(np.float64)

    for lin, obs, g0 in (("anc", pop["anc"], g_anc0), ("plt", pop["plt"], g_plt0)):
        gam = p[f"{lin}.gamma"]
        b[f"{lin}_ref"] = obs * g0 ** (-1.0 / gam)
        b[f"{lin}_obs0"] = obs.astype(np.float64)
        b[f"{lin}_ktr"] = 4.0 / (p[f"{lin}.mtt"] / 24.0)

    b["init"] = dict(
        F=F0.astype(np.float64).copy(),
        R_low=R_lo0.astype(np.float64).copy(),
        R_high=R_hi0.astype(np.float64).copy(),
        P_low=P_lo0.astype(np.float64).copy(),
        P_high=P_hi0.astype(np.float64).copy(),
        D_low=D_lo0.astype(np.float64).copy(),
        D_high=D_hi0.astype(np.float64).copy(),
        mcv=mcv0.copy(),
    )
    b["slopes"] = sl
    b["phi_high0"] = phi_high
    return b


def susceptibility(b, R_low, R_high):
    w = R_high / np.maximum(R_low + R_high, 1e-9)
    return b["s_low"] * (1.0 - w) + b["s_high"] * w, w


def initiate_hu(pop, p, untreated, dose_mg):
    """Keep untreated initial states and start a specified HU prescription."""
    b = dict(untreated)
    b["hu_dose"] = np.broadcast_to(np.asarray(dose_mg, float), pop["wt"].shape).copy()
    b["hu_mgkg"] = b["hu_dose"] / pop["wt"]
    b["cavg_hu0"] = EX.hu_cavg(b["hu_dose"], pop["wt"], pop["egfr"], p, cl_eta=pop.get("hu_cl_eta"))
    return b


# --------------------------------------------------------- exposure tables
def red_cell_exposure(pop, p, dose_mg, tau_h, cl_scale=1.0):
    """Per-subject plasma & red-cell imatinib profiles (cached across scenarios)."""
    n = pop["wt"].size
    if dose_mg <= 0:
        z = np.zeros(n, dtype=np.float64)
        return {"c_rbc_prof": None, "u_prof": None, "u_mean": z,
                "cmax": z.copy(), "cmin": z.copy(), "c_rbc": z.copy()}
    cl = pop["im_cl"] * cl_scale * p.get("im.cyp3a_scale", 1.0)
    c_tot, _ = EX.im_steady_state_profile(dose_mg, tau_h, cl, pop["im_v"], p["im.ka"])
    u_prof = EX.compute_unbound_profile(c_tot, pop["agp"], p)
    c_rbc = EX.red_cell_profile(u_prof, tau_h, p)
    result = {
        "c_rbc_prof": c_rbc,
        "u_prof": u_prof,
        "u_mean": u_prof.mean(axis=1),
        "cmax": c_tot.max(axis=1),
        "cmin": c_tot.min(axis=1),
        "c_rbc": c_rbc.mean(axis=1),
    }
    if p.get("dynamic_imatinib"):
        result["dynamic_dose"] = (dose_mg, tau_h, cl_scale)
    return result


def effect_table(rc, p, n):
    """Tabulate saturable Band 3 and pain-pathway effects across dose-intensity scale s."""
    if rc["c_rbc_prof"] is None:
        tab_e = np.zeros((n, len(S_GRID)), dtype=np.float64)
        tab_p = np.zeros((n, len(S_GRID)), dtype=np.float64)
    else:
        tab_e = np.empty((n, len(S_GRID)), dtype=np.float64)
        tab_p = np.empty((n, len(S_GRID)), dtype=np.float64)
        for j, sv in enumerate(S_GRID):
            tab_e[:, j] = EX.membrane_effect(rc["c_rbc_prof"] * sv, p)
            tab_p[:, j] = EX.pain_effect_profile(rc["u_prof"] * sv, p)
    out = {k: rc[k] for k in ("u_mean", "cmax", "cmin", "c_rbc")}
    out["ebar"] = tab_e
    out["epain"] = tab_p
    if "dynamic_dose" in rc:
        out["dynamic_dose"] = rc["dynamic_dose"]
    return out


def exposure_tables(pop, p, dose_mg, tau_h, cl_scale=1.0):
    rc = red_cell_exposure(pop, p, dose_mg, tau_h, cl_scale)
    return effect_table(rc, p, pop["wt"].size)


# --------------------------------------------------------- vectorized arm
def simulate_arm(pop, p, b, tables, streams, weeks=52, baseline_stats=None,
                 record_weekly=False, include_mortality=False, apply_holds=True,
                 stop_hu_after_days=None, hu_history_mgkg=None, capture_days=()):
    """Simulate one paired arm over `weeks` weeks (fully vectorized over subjects)."""
    n = pop["wt"].size
    dt = float(p["des.dt"])
    steps = int(round(1.0 / dt))
    if steps < 1 or not np.isclose(steps * dt, 1.0):
        raise ValueError("des.dt must divide one day")
    days = int(weeks * 7)
    snapshots = {}
    capture = set(capture_days)
    if any(int(d) != d or not 1 <= d <= days for d in capture):
        raise ValueError("Capture days must be integer follow-up days within the study")
    # Conditional on a supplied history of delivered doses. Do not apply a
    # second adherence or hold process to an observed treatment history.
    if hu_history_mgkg is not None:
        if (apply_holds or p.get("hu_protocol") == "msh" or
                stop_hu_after_days is not None or p["des.adherence"] != 1.):
            raise ValueError("Replay needs full adherence, no simulated holds, titration or stop")
        hu_history_mgkg = np.asarray(hu_history_mgkg, float)
        if (hu_history_mgkg.shape != (days, n) or np.any(~np.isfinite(hu_history_mgkg))
                or np.any(hu_history_mgkg < 0) or np.any(b["hu_mgkg"] <= 0)):
            raise ValueError("Expected finite nonnegative daily doses [days, people] and positive reference doses")
    sl = b["slopes"]
    mon = set(derive.monitoring_days(weeks, schedule=p.get("monitoring", "standard")).tolist())
    titration = None
    if p.get("hu_protocol") == "msh":
        if not np.allclose(b["hu_mgkg"], 15.0):
            raise ValueError("The MSH algorithm requires a 15 mg/kg/day HU starting dose")
        titration = msh_policy.MSHDose(n)
        mon = set(range(14, days + 1, 14))
    marked = p.get("voc_model") == "marked"

    init = b["init"]
    F = init["F"].copy()
    R_low = init["R_low"].copy()
    R_high = init["R_high"].copy()
    P_low = init["P_low"].copy()
    P_high = init["P_high"].copy()
    D_low = init["D_low"].copy()
    D_high = init["D_high"].copy()
    mcv = init["mcv"].copy()

    anc_ktr = float(b["anc_ktr"])
    plt_ktr = float(b["plt_ktr"])
    anc_kc = float(p["anc.kcirc"])
    plt_kc = float(p["plt.kcirc"])
    anc_gam = float(p["anc.gamma"])
    plt_gam = float(p["plt.gamma"])
    anc_n = b["anc_obs0"].copy()
    plt_n = b["plt_obs0"].copy()
    anc_c0 = anc_kc * anc_n / anc_ktr
    plt_c0 = plt_kc * plt_n / plt_ktr
    anc_prol, anc_t1, anc_t2, anc_t3 = anc_c0.copy(), anc_c0.copy(), anc_c0.copy(), anc_c0.copy()
    plt_prol, plt_t1, plt_t2, plt_t3 = plt_c0.copy(), plt_c0.copy(), plt_c0.copy(), plt_c0.copy()

    # Local scalar aliases for hot loop
    cavg_hu0 = b["cavg_hu0"]
    hu_mgkg = b["hu_mgkg"]
    fmax_i = b["fmax_i"]
    F_basal = b["F_basal"]
    mcv_kin = b["mcv_kin"]
    B0_ref = b["B0_ref"]
    B_base = b["B_base"]
    hb_ref = b["hb_ref"]
    retic0 = b["retic0"]
    s_low, s_high = b["s_low"], b["s_high"]
    k_low_i, k_high_i = b["k_low_i"], b["k_high_i"]
    anc_ref, plt_ref = b["anc_ref"], b["plt_ref"]
    lam_base = pop["lam_ref"] * pop["frailty"]

    sl_e_hu, sl_e_im = sl["ery.slope_hu"], sl["ery.slope_im"]
    sl_a_hu, sl_a_im = sl["anc.slope_hu"], sl["anc.slope_im"]
    sl_p_hu, sl_p_im = sl["plt.slope_hu"], sl["plt.slope_im"]
    omega = float(p["marrow.omega"])
    w_sp = float(p.get("marrow.shared_pool", 0.0))
    ec50_hu = float(p["ery.ec50_hu"])
    ery_kF = float(p["ery.kF"])
    ery_kD = b.get("kD_i", float(p["ery.kD"]))
    retic_gain = None
    cell_release = p.get("ery.cell_release", False)
    lag = float(p.get("ery.release_delay_days", 0.))
    stress = float(p.get("ery.residence_elasticity", 0.))
    if not (0 <= lag <= 30 and 0 <= stress <= 2):
        raise ValueError("Invalid erythroid delay or residence elasticity")
    if cell_release and "retic_tau_days" not in b:
        raise ValueError("Cell release needs a calibrated reticulocyte residence time")
    if not cell_release and (lag or stress):
        raise ValueError("Release delay or residence elasticity requires cell release mode")
    if cell_release:
        release = B_base.copy()
        release_gain = -np.expm1(-dt / lag) if lag else 1.
        mcv_ref = init["mcv"]
    if "retic_tau_days" in b:
        retic_gain = -np.expm1(-dt / b["retic_tau_days"])
    ery_gam = float(p["ery.gamma"])
    im_hbf_eff = float(p.get("ery.im_hbf_effect", 0.0))
    mcv_kout = float(p["paule.mcv_kout"])
    mcv_beta = float(p["paule.mcv_beta"])
    mcv_gam = float(p["paule.mcv_gamma"])
    kp, kr, ka, kl = float(p["inj.kp"]), float(p["inj.kr"]), float(p["inj.ka"]), float(p["inj.kl"])
    beta_S, beta_D = float(p["ev.beta_S"]), float(p["ev.beta_D"])
    p_care0 = float(p["ev.p_care"])
    logit_care = float(np.log(p_care0 / (1.0 - p_care0)))
    p_admit = float(p["ev.p_admit"])
    p_acs = float(p["ev.p_acs"])
    p_opioid = float(p["ev.opioid_prob"])
    pain_eff = float(p["ev.pain_effect"])
    ref_days = int(round(p["ev.refractory"]))
    mort_day = (float(p["ev.mort_annual"]) / 365.0) if include_mortality else 0.0

    sig_anc, sig_anc_sev = float(p["sig.anc"]), float(p["sig.anc_severe"])
    sig_plt, sig_retic = float(p["sig.plt"]), float(p["sig.retic"])
    sig_hb, sig_hb_drop, sig_hb_ret = float(p["sig.hb"]), float(p["sig.hb_drop"]), float(p["sig.hb_for_retic"])
    rec_anc, rec_plt, rec_hb, rec_ret = float(p["rec.anc"]), float(p["rec.plt"]), float(p["rec.hb"]), float(p["rec.retic"])
    hu_step_frac = float(p["rec.hu_step_mgkg"]) / np.maximum(hu_mgkg, 5.0)
    assay_cv = float(p["assay.cv"])
    inf_drop_voc = float(p.get("des.inf_drop_voc", 0.0))
    inf_drop_tox = float(p.get("des.inf_drop_tox", 0.0))
    policy_code = POLICY_MAP.get(p.get("policy", "hold_both_stop_im"), 0)

    has_im = bool(tables["u_mean"].max() > 0.0)
    u_mean_tab = tables["u_mean"]
    ebar_tab = tables["ebar"]
    epain_tab = tables["epain"]
    dynamic_pk = None
    if "dynamic_dose" in tables:
        from .dynamic_exposure import ImatinibPK
        dynamic_pk = ImatinibPK(pop, p, *tables["dynamic_dose"], step_h=p.get("im.step_h", 1.))
        twice_daily = tables["dynamic_dose"][1] == 12.0
        pk_total = np.zeros((4, n))
        if twice_daily:
            pm_corr = p.get("im.am_pm_correlation", .5)
            if not 0 <= pm_corr <= 1:
                raise ValueError("im.am_pm_correlation must be in [0, 1]")

    hb = R_low + R_high
    retic = retic0.copy()
    B_now = B_base.copy()

    if baseline_stats is None:
        s0, _ = susceptibility(b, R_low, R_high)
        d0 = (D_low * R_low + D_high * R_high) / np.maximum(hb, 1e-9)
        baseline_stats = {
            "s_mean": s0.copy(), "d_mean": d0.copy(),
            "s_sd": max(float(s0.std()), 0.05), "d_sd": max(float(d0.std()), 0.02),
        }
    s_mean0 = baseline_stats["s_mean"]
    d_mean0 = baseline_stats["d_mean"]
    s_sd0 = float(baseline_stats["s_sd"])
    d_sd0 = float(baseline_stats["d_sd"])

    # Administrative / informative withdrawal schedule
    p_drop = np.full(n, float(p["des.dropout"]))
    if inf_drop_voc > 0.0:
        d_cl = np.clip(float(p["des.dropout"]), 1e-4, 0.99)
        logit_d = np.log(d_cl / (1.0 - d_cl)) + inf_drop_voc * (lam_base - 3.5)
        p_drop = 1.0 / (1.0 + np.exp(-logit_d))
    drop_day = np.full(n, days + 1, dtype=np.int64)
    will_drop = streams["drop_u"] < p_drop
    drop_day[will_drop] = np.clip((streams["drop_t"][will_drop] * days).astype(np.int64), 36, days)

    died = np.zeros(n, dtype=bool)
    death_day = np.full(n, days + 1, dtype=np.int64)

    on_hu = np.ones(n, dtype=bool)
    on_im = np.ones(n, dtype=bool) if has_im else np.zeros(n, dtype=bool)
    dose_frac = np.ones(n, dtype=np.float64)
    in_hold = np.zeros(n, dtype=bool)
    hold_start = np.full(n, -1, dtype=np.int64)
    last_check = np.zeros(n, dtype=np.int64)

    a_adh = float(p["des.adherence"])
    stick = float(p["des.adh_stick"])
    q_resume = 0.0 if a_adh >= 1.0 else min(1.0, a_adh * (1.0 - stick) / (1.0 - a_adh))
    # Start with a stationary Bernoulli draw, then transition once per day.
    adh_state_hu = streams["adh_hu"][:, 0] < a_adh
    adh_state_im = streams["adh_im"][:, 0] < a_adh

    events = np.zeros(n, dtype=np.int64)
    admissions = np.zeros(n, dtype=np.int64)
    acs_events = np.zeros(n, dtype=np.int64)
    opioid_enc = np.zeros(n, dtype=np.int64)
    home_pain_days = np.zeros(n, dtype=np.float64)
    first_voc_day = np.full(n, -1, dtype=np.int64)
    second_voc_day = np.full(n, -1, dtype=np.int64)
    on_tx_events = np.zeros(n, dtype=np.int64)
    on_tx_days = np.zeros(n, dtype=np.float64)
    refractory = np.zeros(n, dtype=np.int64)
    if marked:
        vascular_episodes = np.zeros(n, dtype=np.int64)
        home_episodes = np.zeros(n, dtype=np.int64)
        pain_days_left = np.zeros(n, dtype=np.int64)
        home_duration = int(p.get("ev.home_episode_days", 4))

    signal = np.zeros(n, dtype=bool)
    latent_signal = np.zeros(n, dtype=bool)
    signal_day = np.full(n, -1, dtype=np.int64)
    latent_day = np.full(n, -1, dtype=np.int64)
    first_rec_days = np.full(n, -1.0, dtype=np.float64)
    sig_anc_f = np.zeros(n, dtype=bool)
    sig_plt_f = np.zeros(n, dtype=bool)
    sig_ret_f = np.zeros(n, dtype=bool)
    sig_hb_f = np.zeros(n, dtype=bool)
    sig_anc_sev_f = np.zeros(n, dtype=bool)
    sig_hb_drop_f = np.zeros(n, dtype=bool)
    sig_simult_f = np.zeros(n, dtype=bool)

    nadir_anc = anc_n.copy()
    nadir_plt = plt_n.copy()
    nadir_hb = hb.copy()
    nadir_ret = retic.copy()
    days_below_any = np.zeros(n, dtype=np.float64)
    days_below_anc = np.zeros(n, dtype=np.float64)
    days_off_hu = np.zeros(n, dtype=np.float64)
    days_off_im = np.zeros(n, dtype=np.float64)
    hu_dose_delivered = np.zeros(n, dtype=np.float64)
    hu_prescribed = np.zeros(n, dtype=np.float64)
    im_taken = np.zeros(n, dtype=np.float64)
    n_holds = np.zeros(n, dtype=np.int64)

    weekly = [] if record_weekly else None
    st_ev = streams["event"]
    st_adm = streams["admit"]
    st_acs = streams["acs"]
    st_op = streams["opioid"]
    st_ass = streams["assay"]
    st_ahu = streams["adh_hu"]
    st_aim = streams["adh_im"]
    st_dth = streams["death_u"]
    st_tdr = streams["tox_drop_u"]
    # Unidentified additional visit-to-visit variation, tested separately.
    cv = float(p.get("cbc.extra_cv", 0.))
    if not 0 <= cv <= 1:
        raise ValueError("Invalid CBC variability")
    if cv:
        lab_rng = np.random.default_rng(int(p["cbc.seed"]))
        lab_sd = np.sqrt(np.log1p(cv**2))

    for day in range(days):
        if mort_day > 0.0:
            new_death = (~died) & (day < drop_day) & (st_dth[:, day] < mort_day)
            died |= new_death
            death_day = np.where(new_death, day, death_day)

        alive = (day < drop_day) & (day < death_day)

        # Persistent adherence chain
        if day and 0 < a_adh < 1:
            u1, u2 = st_ahu[:, day], st_aim[:, day]
            adh_state_hu = np.where(adh_state_hu, u1 < stick, u1 < q_resume)
            adh_state_im = np.where(adh_state_im, u2 < stick, u2 < q_resume)

        hu_available = on_hu if stop_hu_after_days is None or day < stop_hu_after_days else False
        if hu_history_mgkg is not None:
            hu_available = hu_history_mgkg[day] > 0
            dose_frac = hu_history_mgkg[day] / hu_mgkg
        s_hu = adh_state_hu * hu_available * dose_frac
        s_im = adh_state_im & on_im
        # CBC decisions at the end of the day affect tomorrow's dose.
        days_off_hu += np.logical_not(hu_available) & alive
        hu_prescribed += alive * hu_available * dose_frac
        hu_dose_delivered += alive * s_hu
        if has_im:
            days_off_im += (~on_im) & alive
            im_taken += alive & s_im
        cavg_hu = cavg_hu0 * s_hu
        if dynamic_pk is not None:
            if twice_daily:
                pm_probability = pm_corr * adh_state_im + (1 - pm_corr) * a_adh
                pm_taken = on_im & (streams["adh_im_pm"][:, day] < pm_probability)
                daily = dynamic_pk.step(s_im & alive, pm_taken & alive)
            else:
                daily = dynamic_pk.step(s_im & alive)
            u_im, ebar, epain = daily["u_mean"], daily["ebar"], daily["epain"]
            pk_total += alive * np.array([u_im, daily["c_rbc"], ebar, epain])
        elif has_im:
            u_im = u_mean_tab * s_im
            ebar = ebar_tab[:, -1] * s_im
            epain = epain_tab[:, -1] * s_im
        else:
            u_im = 0.0
            ebar = 0.0
            epain = 0.0

        # Proliferation retention (exact g <= 1)
        H_e = sl_e_hu * cavg_hu
        I_e = sl_e_im * u_im
        g_ery = np.minimum(np.exp(-H_e - I_e - omega * H_e * I_e), 1.0)
        H_a = sl_a_hu * cavg_hu
        I_a = sl_a_im * u_im
        g_anc = np.minimum(np.exp(-H_a - I_a - omega * H_a * I_a), 1.0)
        H_p = sl_p_hu * cavg_hu
        I_p = sl_p_im * u_im
        g_plt = np.minimum(np.exp(-H_p - I_p - omega * H_p * I_p), 1.0)

        if w_sp > 0.0:
            g_sh = np.cbrt(g_anc * g_plt * g_ery)
            g_anc = (1.0 - w_sp) * g_anc + w_sp * g_sh
            g_plt = (1.0 - w_sp) * g_plt + w_sp * g_sh
            g_ery = (1.0 - w_sp) * g_ery + w_sp * g_sh

        e_hu = cavg_hu / (ec50_hu + cavg_hu)
        F_star = fmax_i * e_hu + F_basal
        if im_hbf_eff != 0.0 and has_im:
            F_star = F_star * (1.0 + im_hbf_eff * epain)
        F_star = np.clip(F_star, 0.0, 0.95)

        inh_mcv = np.clip(mcv_beta * np.power(np.maximum(cavg_hu, 0.0), mcv_gam), 0.0, 0.45)
        mcv_decay = mcv_kout * (1.0 - inh_mcv)
        one_minus_e = 1.0 - ebar
        kp_s_lo = kp * s_low * one_minus_e
        kp_s_hi = kp * s_high * one_minus_e

        for _ in range(steps):
            F = np.clip(F + dt * ery_kF * (F_star - F), 0.0, 0.95)
            hb = np.maximum(R_low + R_high, 0.5)
            B_now = B0_ref * g_ery * np.power(hb_ref / hb, ery_gam)
            if cell_release:
                # Production has Hb mass units. A reticulocyte count requires
                # division by Hb per new cell, approximated by MCV/3 in pg.
                # The same released mass enters red cells exactly once.
                if lag:
                    release += release_gain * (B_now - release)
                    B_now = release
                flux_ratio = (B_now / B_base) * (mcv_ref / mcv)
                if stress:
                    relative_tau = np.clip(flux_ratio ** stress, .5, 2.)
                    gain = -np.expm1(-dt / (b["retic_tau_days"] * relative_tau))
                    retic += gain * (retic0 * flux_ratio * relative_tau - retic)
                else:
                    retic += retic_gain * (retic0 * flux_ratio - retic)
            elif retic_gain is not None:
                retic += retic_gain * (retic0 * B_now / B_base - retic)

            P_low = np.clip(P_low + dt * (kp_s_lo * (1.0 - P_low) - kr * P_low), 0.0, 1.0)
            D_low = np.clip(D_low + dt * (ka * P_low * (1.0 - D_low) - kl * D_low), 0.0, 1.0)
            P_high = np.clip(P_high + dt * (kp_s_hi * (1.0 - P_high) - kr * P_high), 0.0, 1.0)
            D_high = np.clip(D_high + dt * (ka * P_high * (1.0 - D_high) - kl * D_high), 0.0, 1.0)

            R_low = np.maximum(R_low + dt * (B_now * (1.0 - F) - (k_low_i + ery_kD * D_low) * R_low), 1e-3)
            R_high = np.maximum(R_high + dt * (B_now * F - (k_high_i + ery_kD * D_high) * R_high), 1e-3)
            mcv = np.maximum(mcv + dt * (mcv_kin - mcv_decay * mcv), 55.0)

            # Neutrophil Friberg
            an_c = np.maximum(anc_n, 1e-3)
            fb_a = np.power(anc_ref / an_c, anc_gam)
            ap_new = np.maximum(anc_prol + dt * anc_ktr * anc_prol * (g_anc * fb_a - 1.0), 1e-6)
            at1_new = np.maximum(anc_t1 + dt * anc_ktr * (anc_prol - anc_t1), 1e-6)
            at2_new = np.maximum(anc_t2 + dt * anc_ktr * (anc_t1 - anc_t2), 1e-6)
            at3_new = np.maximum(anc_t3 + dt * anc_ktr * (anc_t2 - anc_t3), 1e-6)
            anc_n = np.maximum(an_c + dt * (anc_ktr * anc_t3 - anc_kc * an_c), 1e-3)
            anc_prol, anc_t1, anc_t2, anc_t3 = ap_new, at1_new, at2_new, at3_new

            # Platelet Friberg
            pn_c = np.maximum(plt_n, 1e-3)
            fb_p = np.power(plt_ref / pn_c, plt_gam)
            pp_new = np.maximum(plt_prol + dt * plt_ktr * plt_prol * (g_plt * fb_p - 1.0), 1e-6)
            pt1_new = np.maximum(plt_t1 + dt * plt_ktr * (plt_prol - plt_t1), 1e-6)
            pt2_new = np.maximum(plt_t2 + dt * plt_ktr * (plt_t1 - plt_t2), 1e-6)
            pt3_new = np.maximum(plt_t3 + dt * plt_ktr * (plt_t2 - plt_t3), 1e-6)
            plt_n = np.maximum(pn_c + dt * (plt_ktr * plt_t3 - plt_kc * pn_c), 1e-3)
            plt_prol, plt_t1, plt_t2, plt_t3 = pp_new, pt1_new, pt2_new, pt3_new

        hb = R_low + R_high
        if retic_gain is None:
            retic = retic0 * B_now / B_base

        # Daily latent safety tracking & nadirs (only while under observation)
        nadir_anc = np.where(alive, np.minimum(nadir_anc, anc_n), nadir_anc)
        nadir_plt = np.where(alive, np.minimum(nadir_plt, plt_n), nadir_plt)
        nadir_hb = np.where(alive, np.minimum(nadir_hb, hb), nadir_hb)
        nadir_ret = np.where(alive, np.minimum(nadir_ret, retic), nadir_ret)

        lat_a = alive & (anc_n < sig_anc)
        lat_p = alive & (plt_n < sig_plt)
        lat_r = alive & (retic < sig_retic) & (hb < sig_hb_ret)
        lat_h = alive & (hb < sig_hb)
        lat_any = lat_a | lat_p | lat_r | lat_h
        latent_day[lat_any & ~latent_signal] = day + 1
        latent_signal |= lat_any
        days_below_any += lat_any
        days_below_anc += lat_a
        sig_anc_sev_f |= alive & (anc_n < sig_anc_sev)
        sig_hb_drop_f |= alive & ((hb_ref - hb) >= sig_hb_drop)
        sig_simult_f |= (lat_a.astype(np.int64) + lat_p.astype(np.int64) + (lat_r | lat_h).astype(np.int64)) >= 2

        # Latent sickling event vs care-seeking vs admission
        w_hi = R_high / np.maximum(hb, 1e-9)
        s_bar = s_low * (1.0 - w_hi) + s_high * w_hi
        d_bar = (D_low * R_low + D_high * R_high) / np.maximum(hb, 1e-9)
        dS = (s_bar - s_mean0) / s_sd0
        dD = (d_bar - d_mean0) / d_sd0

        lam_lat_day = (lam_base * np.exp(beta_S * dS + beta_D * dD)) / (365.0 * p_care0)
        eligible = alive & (refractory == 0)
        if marked:
            latent, hit, acs, home = voc_observation.observe_episodes(
                lam_lat_day, st_ev[:, day], streams["care"][:, day], st_acs[:, day],
                eligible, p_care0, p_acs, pain_eff, epain)
            vascular_episodes += latent
            home_episodes += home
            pain_days_left[home] = home_duration
            home_pain_days += alive & (pain_days_left > 0)
            pain_days_left = np.maximum(pain_days_left - 1, 0)
            refractory_hit = latent
        else:
            p_care = 1.0 / (1.0 + np.exp(-(logit_care - pain_eff * epain)))
            lam_att_day = lam_lat_day * p_care
            home_pain_days += np.where(alive, lam_lat_day * (1.0 - p_care) * 3.5, 0.0)
            hit = eligible & (st_ev[:, day] < -np.expm1(-lam_att_day))
            acs = hit & (st_acs[:, day] < p_acs)
            refractory_hit = hit

        on_assigned = alive & hu_available & ((not has_im) | on_im)
        on_tx_days += on_assigned

        events += hit
        first_voc_day = np.where(hit & (first_voc_day < 0), day + 1, first_voc_day)
        second_voc_day[hit & (events == 2)] = day + 1
        on_tx_events += hit & on_assigned
        admissions += hit & (st_adm[:, day] < p_admit)
        acs_events += acs
        opioid_enc += hit & (st_op[:, day] < p_opioid)
        refractory = np.where(refractory_hit, ref_days, np.maximum(refractory - 1, 0))

        # Scheduled blood counts, signal detection & interruption policy
        due = in_hold & alive & ((day - last_check) >= 7)
        if titration is not None:
            due = np.zeros(n, dtype=bool)
        if (day + 1) in mon:
            due |= alive
        if due.any():
            noise = np.maximum(1.0 + assay_cv * st_ass[:, day], 0.5)
            m_anc = anc_n * noise
            m_plt = plt_n * noise
            m_hb = hb * noise
            m_ret = retic * noise
            if cv:
                # Key to calendar day, not number of visits, to preserve
                # paired comparisons when extra unscheduled visits occur.
                lab_rng = np.random.default_rng([int(p["cbc.seed"]), day])
                extra = lab_rng.lognormal(-.5 * lab_sd**2, lab_sd, (3, n))
                m_anc *= extra[0]
                m_plt *= extra[1]
                m_ret *= extra[2]

            sa = due & (m_anc < sig_anc)
            sp = due & (m_plt < sig_plt)
            sr = due & (m_ret < sig_retic) & (m_hb < sig_hb_ret)
            sh = due & (m_hb < sig_hb)
            any_sig = sa | sp | sr | sh
            if titration is not None:
                toxic, borderline = msh_policy.classify_counts(m_anc, m_plt, m_hb, m_ret, hb_ref)
                any_sig = due & toxic

            sig_anc_f |= sa
            sig_plt_f |= sp
            sig_ret_f |= sr
            sig_hb_f |= sh

            new_sig = any_sig & ~signal
            signal_day = np.where(new_sig, day + 1, signal_day)
            signal |= any_sig

            if titration is not None:
                start, rec = titration.visit(day + 1, due, toxic, borderline)
                in_hold = titration.holding
                dose_frac = titration.fraction
                on_hu = ~in_hold & (dose_frac > 0)
            else:
                # Turning off holds is a diagnostic for isolating direct PD.
                start = any_sig & ~in_hold & apply_holds
                in_hold |= start
                on_hu = np.where(start, False, on_hu)
                if policy_code in (0, 2):
                    on_im = np.where(start, False, on_im)
                if inf_drop_tox > 0.0:
                    ae_drop = start & (st_tdr < inf_drop_tox)
                    drop_day = np.where(ae_drop, np.minimum(drop_day, day + 1), drop_day)
                rec = (in_hold & due & ~any_sig
                       & (m_anc >= rec_anc) & (m_plt >= rec_plt) & (m_hb > rec_hb)
                       & ~((m_ret < rec_ret) & (m_hb < sig_hb_ret)))
                can_restart = rec & (n_holds + start < 2)
                on_hu = np.where(can_restart, True, on_hu)
                dose_frac = np.where(can_restart, np.maximum(dose_frac - hu_step_frac, 0.25), dose_frac)
                if policy_code == 2 and has_im:
                    on_im = np.where(can_restart, True, on_im)
                in_hold = np.where(rec, False, in_hold)
            n_holds += start
            hold_start = np.where(start, day, hold_start)
            first_rec_days = np.where(rec & (first_rec_days < 0.0) & (hold_start >= 0),
                                      (day - hold_start).astype(np.float64), first_rec_days)
            last_check = np.where(due, day, last_check)

        if day + 1 in capture:
            snapshots[day + 1] = dict(
                hb=hb.copy(), mcv=mcv.copy(), retic=retic.copy(), anc=anc_n.copy(),
                plt=plt_n.copy(), delivered_mgkg=s_hu * hu_mgkg,
                hbf=100 * (p["ery.hbf_low"] * R_low + p["ery.hbf_high"] * R_high) / hb,
                observed=alive.copy(), holds=n_holds.copy())
        if record_weekly and (day + 1) % 7 == 0:
            al = alive
            if al.any():
                hb_al = hb[al]
                hbf_al = 100.0 * (p["ery.hbf_low"] * R_low[al] + p["ery.hbf_high"] * R_high[al]).sum() / hb_al.sum()
                weekly.append(dict(
                    day=day + 1, hb=float(hb_al.mean()), hbf=float(hbf_al),
                    anc=float(anc_n[al].mean()), plt=float(plt_n[al].mean()),
                    retic=float(retic[al].mean()), d_bar=float(d_bar[al].mean()),
                    on_hu=float(on_hu[al].mean()), on_im=float(on_im[al].mean()),
                    mcv=float(mcv[al].mean()),
                ))

    obs_days = np.minimum(np.minimum(drop_day, death_day), days).astype(np.float64)
    hbf_pct = 100.0 * (p["ery.hbf_low"] * R_low + p["ery.hbf_high"] * R_high) / np.maximum(hb, 1e-9)
    d_bar = (D_low * R_low + D_high * R_high) / np.maximum(hb, 1e-9)
    s_bar = susceptibility(b, R_low, R_high)[0]

    deform_obs = np.clip(d_bar * (1.0 + p["obs.deform_cv"] * st_ass[:, -1]), 0.0, 1.5)
    mp_obs = np.clip((1.0 + 2.5 * d_bar) * (1.0 + p["obs.mp_cv"] * st_ass[:, -2]), 0.1, 10.0)

    im_fraction = im_taken / np.maximum(obs_days, 1.0)
    e_adh = ebar_tab[:, -1] * im_fraction
    ep_adh = epain_tab[:, -1] * im_fraction
    u_mean, c_rbc = u_mean_tab * im_fraction, tables["c_rbc"] * im_fraction
    if dynamic_pk is not None:
        u_mean, c_rbc, e_adh, ep_adh = pk_total / np.maximum(obs_days, 1.)

    out = dict(
        events=events, admissions=admissions, acs_events=acs_events,
        opioid_enc=opioid_enc, home_pain_days=home_pain_days,
        first_voc_day=first_voc_day, second_voc_day=second_voc_day,
        on_tx_events=on_tx_events, on_tx_py=on_tx_days / 365.0,
        deaths=died, person_years=obs_days / 365.0, obs_days=obs_days,
        signal=signal, latent_signal=latent_signal, signal_day=signal_day, latent_day=latent_day,
        completed=obs_days == days,
        recovery_days=first_rec_days,
        sig_anc=sig_anc_f, sig_plt=sig_plt_f, sig_retic=sig_ret_f, sig_hb=sig_hb_f,
        sig_anc_severe=sig_anc_sev_f, sig_hb_drop=sig_hb_drop_f, sig_simult=sig_simult_f,
        nadir_anc=nadir_anc, nadir_plt=nadir_plt, nadir_hb=nadir_hb, nadir_retic=nadir_ret,
        days_below_any=days_below_any, days_below_anc=days_below_anc,
        days_off_hu=days_off_hu, days_off_im=days_off_im,
        hu_exposure_lost_pct=100.0 * (obs_days - hu_dose_delivered) / np.maximum(obs_days, 1.0),
        hu_policy_lost_pct=100.0 * (obs_days - hu_prescribed) / np.maximum(obs_days, 1.0),
        n_holds=n_holds,
        hb=hb, hbf=hbf_pct, mcv=mcv, anc=anc_n, plt=plt_n, retic=retic,
        d_bar=d_bar, s_bar=s_bar, deform_obs=deform_obs, mp_obs=mp_obs,
        ebar=e_adh, epain=ep_adh,
        u_mean=u_mean, c_rbc=c_rbc,
        u_full=u_mean_tab, c_rbc_full=tables["c_rbc"],
        cmax=tables["cmax"], cmin=tables["cmin"],
    )
    if record_weekly:
        out["weekly"] = weekly
    if capture:
        out["snapshots"] = snapshots
    if marked:
        out.update(vascular_episodes=vascular_episodes, home_episodes=home_episodes)
    if titration is not None:
        out.update(final_hu_mgkg=hu_mgkg * dose_frac * on_hu,
                   mean_delivered_hu_mgkg=hu_mgkg * hu_dose_delivered / np.maximum(obs_days, 1.0),
                   established_mtd=titration.mtd)
    return out


def make_streams(n, days, rng, extended=False):
    """Pre-drawn random streams shared across paired arms within a parameter draw."""
    streams = {
        "event": rng.random((n, days)),
        "admit": rng.random((n, days)),
        "acs": rng.random((n, days)),
        "opioid": rng.random((n, days)),
        "assay": rng.standard_normal((n, days)),
        "adh_hu": rng.random((n, days)),
        "adh_im": rng.random((n, days)),
        "drop_u": rng.random(n),
        "drop_t": rng.random(n),
        "death_u": rng.random((n, days)),
        "tox_drop_u": rng.random(n),
    }
    if extended:
        streams["adh_im_pm"] = rng.random((n, days))
        streams["care"] = rng.random((n, days))
    return streams
