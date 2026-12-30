"""Derived constants: feedback-corrected drug slopes and blood-count monitoring schedules."""
import numpy as np


def slopes(p):
    """Convert steady-state suppression targets into Friberg proliferation slopes.

    For the Friberg structure the steady-state count satisfies
    N_ss / N_ref = g**(1/gamma) with g = exp(-H - I - omega*H*I).
    A target steady-state suppression s at reference exposure C_ref implies
    slope = -gamma * ln(s) / C_ref. Erythroid production is a direct flux
    with separate Hb feedback. Its specified multiplier at fixed Hb requires
    slope = -ln(s) / C_ref. Each imatinib slope is additionally scaled
    by `{lin}.slope_im_mult` so stress tests (e.g., zero suppression or 2x
    sensitivity) act cleanly without dead parameters.
    """
    out = {}
    for lin, gam in (("anc", p["anc.gamma"]), ("plt", p["plt.gamma"]), ("ery", 1.0)):
        s_hu = float(np.clip(p[f"{lin}.supp_hu"], 1e-3, 1.0))
        s_im = float(np.clip(p[f"{lin}.supp_im"], 1e-3, 1.0))
        mult = float(p.get(f"{lin}.slope_im_mult", 1.0))
        out[f"{lin}.slope_hu"] = -gam * np.log(s_hu) / p["hu.cavg_ref"]
        out[f"{lin}.slope_im"] = (-gam * np.log(s_im) / p["im.u_ref"]) * mult
    return out


def monitoring_days(weeks=52, schedule="standard"):
    """Scheduled blood-count monitoring days.

    - standard: weekly through week 8, every 2 weeks through week 16, monthly thereafter (proposal).
    - biweekly: every 14 days throughout (Droxia label titration schedule).
    - monthly:  every 28 days throughout (lower-intensity surveillance stress test).
    """
    max_day = int(weeks * 7)
    if schedule == "biweekly":
        return np.arange(14, max_day + 1, 14, dtype=np.int64)
    if schedule == "monthly":
        return np.arange(28, max_day + 1, 28, dtype=np.int64)
    # standard proposal schedule
    days = list(range(7, min(57, max_day + 1), 7))
    for d in (70, 84, 98, 112):
        if d <= max_day:
            days.append(d)
    d = 112 + 28
    while d <= max_day:
        days.append(d)
        d += 28
    return np.array(sorted(set(days)), dtype=np.int64)
