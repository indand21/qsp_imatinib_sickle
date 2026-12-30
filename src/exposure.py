"""
Exposure module: hydroxyurea (Pressiat 2021 & Paule 2011) and imatinib (Widmer 2006
& Haouala 2013) pharmacokinetics, nonlinear AGP protein binding (without double-counting
AGP), CYP3A / CGP74588 active metabolite modulation, red-cell partitioning, and
within-interval averaged Band 3 and pain-pathway responses.
"""
import numpy as np
from scipy.special import exprel


# ---------------------------------------------------------------- hydroxyurea
def hu_clearance(wt, egfr, p, pk_model=None):
    """Apparent oral clearance (L/h).

    - pressiat (default): CL = CL_ref * (wt/70)^0.75 * (egfr/112)^egfr_exp
    - paule:              CL = 11.6 * (wt/70)^0.75 (Paule et al. 2011)
    """
    mode = pk_model or p.get("hu_pk_model", "pressiat")
    wt = np.asarray(wt, float)
    if mode == "paule":
        return p["hu_paule.cl"] * (wt / 70.0) ** 0.75
    egfr = np.asarray(egfr, float)
    return (p["hu.cl"]
            * (wt / 70.0) ** 0.75
            * (np.maximum(egfr, 10.0) / p["hu.egfr_ref"]) ** p["hu.egfr_exp"])


def hu_cavg(dose_mg_day, wt, egfr, p, cl_eta=None, pk_model=None):
    """Average steady-state concentration (mg/L) under linear PK."""
    cl = hu_clearance(wt, egfr, p, pk_model=pk_model)
    if cl_eta is not None:
        cl = cl * np.asarray(cl_eta, float)
    return np.asarray(dose_mg_day, float) / (cl * 24.0)


def hu_two_compartment(dose_mg, tau_h, wt, egfr, p, pk_model=None,
                       n_per_interval=240, n_intervals=20):
    """Full 2-compartment oral HU profile for one individual (RK4 / sub-stepped).

    Supports both Pressiat/CPT-2026 (CL, V1, Q, V2, ka) and Paule 2011
    (CL, Vc, kcp, kpc, ka) parameterizations.
    Returns (t_hours_last_interval, concentration_mg_per_L).
    """
    mode = pk_model or p.get("hu_pk_model", "pressiat")
    cl = float(hu_clearance(wt, egfr, p, pk_model=mode))
    if mode == "paule":
        v1 = p["hu_paule.vc"] * (wt / 70.0)
        ka = p["hu_paule.ka"]
        k12 = p["hu_paule.kcp"]
        k21 = p["hu_paule.kpc"]
        k10 = cl / v1
        n_intervals = max(n_intervals, 45)   # Paule kpc=0.004/h has ~35 d slow equilibration
    else:
        v1 = p["hu.v1"] * (wt / 70.0)
        v2 = p["hu.v2"] * (wt / 70.0)
        q = p["hu.q"] * (wt / 70.0) ** 0.75
        ka = p["hu.ka"]
        k12 = q / v1
        k21 = q / v2
        k10 = cl / v1

    dt = tau_h / n_per_interval
    a_gut = a1 = a2 = 0.0
    t_out = np.empty(n_per_interval)
    c_out = np.empty(n_per_interval)

    def deriv(g, x1, x2):
        dg = -ka * g
        dx1 = ka * g - (k10 + k12) * x1 + k21 * x2
        dx2 = k12 * x1 - k21 * x2
        return dg, dx1, dx2

    for i in range(n_intervals):
        a_gut += dose_mg
        for j in range(n_per_interval):
            if i == n_intervals - 1:
                t_out[j] = j * dt
                c_out[j] = a1 / v1
            k1g, k1a, k1b = deriv(a_gut, a1, a2)
            k2g, k2a, k2b = deriv(a_gut + 0.5 * dt * k1g, a1 + 0.5 * dt * k1a, a2 + 0.5 * dt * k1b)
            k3g, k3a, k3b = deriv(a_gut + 0.5 * dt * k2g, a1 + 0.5 * dt * k2a, a2 + 0.5 * dt * k2b)
            k4g, k4a, k4b = deriv(a_gut + dt * k3g, a1 + dt * k3a, a2 + dt * k3b)
            a_gut += (dt / 6.0) * (k1g + 2 * k2g + 2 * k3g + k4g)
            a1 += (dt / 6.0) * (k1a + 2 * k2a + 2 * k3a + k4a)
            a2 += (dt / 6.0) * (k1b + 2 * k2b + 2 * k3b + k4b)
    return t_out, c_out


def paule_hbf_mcv_trajectories(days, cavg_hu, hbf0, mcv0, p, dt=0.5):
    """Reproduce Paule et al. (2011) adult HbF% and MCV turnover PD trajectories.

    In Paule Tables 4 & 5:
      d(HbF)/dt = Kin_F - Kout_F * (1 - Imax_F) * HbF      (for HU > 0; calibrated at steady state)
      d(MCV)/dt = Kin_M - Kout_M * (1 - beta * C^gamma) * MCV
    Returns dict with arrays 'day', 'hbf', 'mcv'.
    """
    n_steps = int(round(days / dt))
    hbf = np.full_like(np.asarray(hbf0, float), hbf0, dtype=float)
    mcv = np.full_like(np.asarray(mcv0, float), mcv0, dtype=float)
    cavg = np.asarray(cavg_hu, float)
    kin_f = hbf * p["paule.hbf_kout"]        # individual baseline equilibrium
    kin_m = mcv * p["paule.mcv_kout"]
    imax_f = p["paule.hbf_imax"] * (cavg > 0.05)
    inh_m = np.clip(p["paule.mcv_beta"] * np.maximum(cavg, 0.0) ** p["paule.mcv_gamma"], 0.0, 0.45)

    out_d, out_f, out_m = [], [], []
    for s in range(n_steps + 1):
        if s % int(round(1.0 / dt)) == 0:
            out_d.append(s * dt)
            out_f.append(hbf.copy())
            out_m.append(mcv.copy())
        hbf = np.maximum(hbf + dt * (kin_f - p["paule.hbf_kout"] * (1.0 - imax_f) * hbf), 0.1)
        mcv = np.maximum(mcv + dt * (kin_m - p["paule.mcv_kout"] * (1.0 - inh_m) * mcv), 50.0)
    return {"day": np.array(out_d), "hbf": np.array(out_f), "mcv": np.array(out_m)}


# ------------------------------------------------------------------- imatinib
def im_unbound_fraction_power(agp, p):
    """Power-law AGP-dependent unbound fraction, clipped to physiological range."""
    fu = p["im.fu"] * (p["im.agp_ref"] / np.asarray(agp, float)) ** p["im.agp_exp"]
    return np.clip(fu, 0.005, 0.40)


def im_unbound_haouala(c_tot_umol, agp_gL, p):
    """Exact 1:1 nonlinear molar AGP binding (Haouala et al. 2013, Kd = 319 ng/mL).

    Solves C_tot = C_u + B_max * C_u / (Kd + C_u), where B_max = [AGP] in umol/L
    and Kd = 319 ng/mL = 0.6463 umol/L. Positive root of quadratic:
      C_u^2 + (Kd + B_max - C_tot) * C_u - Kd * C_tot = 0.
    """
    kd_umol = p["im.kd_agp_ngml"] / p["im.mw"]               # ng/mL / (g/mol) = umol/L
    bmax_umol = (np.asarray(agp_gL, float) * 1e6) / p["im.agp_mw"]
    if bmax_umol.ndim == 1 and c_tot_umol.ndim == 2:
        bmax_umol = bmax_umol[:, None]
    b = kd_umol + bmax_umol - c_tot_umol
    root = np.sqrt(np.maximum(b * b + 4.0 * kd_umol * c_tot_umol, 0.0))
    # Rationalize when b is positive to preserve free drug at low concentration.
    denom = np.where(b >= 0.0, b + root, 1.0)
    return np.where(b >= 0.0, 2.0 * kd_umol * c_tot_umol / denom, 0.5 * (root - b))


def im_steady_state_profile(dose_mg, tau_h, cl, v, ka, n=96):
    """Vectorized steady-state 1-compartment oral profile (mg/L).

    cl, v are arrays of length N. Returns (N, n) concentrations and time grid (n,) in h.
    """
    cl = np.asarray(cl, float)[:, None]
    v = np.asarray(v, float)[:, None]
    ka_arr = np.full_like(cl, ka) if np.isscalar(ka) else np.asarray(ka, float)[:, None]
    ke = cl / v
    t = np.linspace(0.0, tau_h, n, endpoint=False)
    # Evaluate the divided difference of h(k) = exp(-k*t)/(1-exp(-k*tau)).
    # Sorting the rates keeps both exponents nonpositive. Since exprel(0)=1,
    # coincident rates give the exact limit -h'(k) without subtractive loss.
    slow, fast = np.minimum(ka_arr, ke), np.maximum(ka_arr, ke)
    gap = fast - slow
    d_slow, d_fast = -np.expm1(-slow * tau_h), -np.expm1(-fast * tau_h)
    current = np.exp(-slow * t) * t * exprel(-gap * t)
    carry = np.exp(-fast * t - slow * tau_h) * tau_h * exprel(-gap * tau_h) / d_fast
    return (dose_mg / v) * ka_arr * (current + carry) / d_slow, t


def red_cell_profile(u_umol, tau_h, p):
    """Exact periodic steady-state intracellular concentration (umol/L) for dC/dt = ke*(K*U - C)."""
    n = u_umol.shape[1]
    dt_h = tau_h / n
    ke_h = p["rbc.ke"] / 24.0
    k = p["rbc.K"]
    decay = np.exp(-ke_h * dt_h)
    gain = -np.expm1(-ke_h * dt_h)

    c = np.zeros(u_umol.shape[0])
    for j in range(n):
        c = decay * c + gain * k * u_umol[:, j]
    c0 = c / max(-np.expm1(-ke_h * tau_h), 1e-12)

    out = np.empty_like(u_umol)
    c = c0
    for j in range(n):
        out[:, j] = c
        c = decay * c + gain * k * u_umol[:, j]
    return out


def membrane_effect(c_rbc_umol, p):
    """E(C) = Emax * C / (EC50 + C), averaged over the dosing interval."""
    e = p["mem.emax"] * c_rbc_umol / (p["mem.ec50"] + c_rbc_umol)
    return e.mean(axis=1)


def pain_effect_profile(u_umol, p):
    """Saturable KIT/mast-cell pain response averaged over the dosing interval."""
    e = u_umol / (p["ev.pain_ec50"] + u_umol)
    return e.mean(axis=1)


def compute_unbound_profile(c_tot_mgL, agp_gL, p, bind_model=None):
    """Convert total plasma imatinib (mg/L) -> unbound plasma (umol/L) without AGP double-counting.

    - power:        fu = im.fu * (agp_ref/agp)^agp_exp (base illustrative scaling)
    - haouala:      exact Haouala 2013 1:1 AGP binding equation (Kd = 319 ng/mL)
    - constant_clu: low-extraction-ratio invariant unbound exposure (fu_i cancels
                    in CL_total = fu_i * CL_u, so C_u = C_tot_base * im.fu; avoids
                    double-counting AGP through both clearance and binding).
    Active metabolite CGP74588 adds (1 + im.met_frac) active unbound-equivalent exposure.
    """
    mode = bind_model or p.get("im_bind_model", "power")
    to_umol = 1000.0 / p["im.mw"]
    c_tot_umol = c_tot_mgL * to_umol
    if mode == "haouala":
        u_umol = im_unbound_haouala(c_tot_umol, agp_gL, p)
    elif mode == "constant_clu":
        u_umol = c_tot_umol * p["im.fu"]
    else:
        fu = im_unbound_fraction_power(agp_gL, p)[:, None]
        u_umol = c_tot_umol * fu
    return u_umol * (1.0 + p.get("im.met_frac", 0.0))


def imatinib_exposure(dose_mg, tau_h, wt, agp, cl, v, p):
    """Compute per-subject steady-state imatinib PK and pharmacodynamic summaries."""
    n = len(np.atleast_1d(cl))
    if dose_mg <= 0:
        z = np.zeros(n)
        return {"ebar": z, "epain": z.copy(), "u_umol": z.copy(), "c_umol": z.copy(),
                "c_rbc": z.copy(), "cmax": z.copy(), "cmin": z.copy()}
    cl_eff = np.asarray(cl, float) * p.get("im.cyp3a_scale", 1.0)
    c_tot, _ = im_steady_state_profile(dose_mg, tau_h, cl_eff, v, p["im.ka"])
    u_umol = compute_unbound_profile(c_tot, agp, p)
    c_rbc = red_cell_profile(u_umol, tau_h, p)
    to_umol = 1000.0 / p["im.mw"]
    return {
        "ebar": membrane_effect(c_rbc, p),
        "epain": pain_effect_profile(u_umol, p),
        "u_umol": u_umol.mean(axis=1),
        "c_umol": (c_tot * to_umol).mean(axis=1),
        "c_rbc": c_rbc.mean(axis=1),
        "cmax": c_tot.max(axis=1),
        "cmin": c_tot.min(axis=1),
    }
