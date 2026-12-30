"""Post-lock mechanistic diagnostic. Do not fit clinical event effects to an assay signal."""
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

from design_assay import LAB
from src.publication_model import model


def ceiling(hours, removal_per_day):
    """Instantaneous complete blockade with no stimulation of dephosphorylation."""
    if np.any(np.asarray(hours) < 0) or removal_per_day <= 0:
        raise ValueError("Nonnegative time and positive removal rate required")
    return -np.expm1(-removal_per_day * np.asarray(hours) / 24.)


def signal(p, free, hours, speed=1., immediate=False):
    """A constant bath is a design scenario. The two cell types start at equilibrium.

    Calculate fractional reduction within each cell class under the daily P
    equation with constant free bath and optional finite equilibration time.
    No hemolysis, turnover of whole cells or clinical risk model is used here.
    """
    hours = np.asarray(hours, float)
    if not np.isfinite([free,speed]).all() or free < 0 or speed <= 0:
        raise ValueError("Invalid concentration or rate scale")
    if hours.ndim != 1 or not len(hours) or np.any(hours <= 0) or np.any(np.diff(hours) <= 0):
        raise ValueError("Use ordered positive times")
    cell = p["rbc.K"] * free
    forward = speed * p["inj.kp"] * p["inj.s_base"] * np.array([1., 1.-p["inj.hbf_prot"]])
    reverse = speed * p["inj.kr"]
    initial = forward/(forward + reverse)

    def rhs(day, state):
        exposure = cell if immediate else cell * -np.expm1(-p["rbc.ke"] * day)
        effect = p["mem.emax"] * exposure/(exposure + p["mem.ec50"])
        return forward * (1.-effect)*(1.-state) - reverse*state

    result = solve_ivp(rhs, [0, hours[-1]/24.], initial, t_eval=hours/24., method="Radau",
                       atol=1e-12, rtol=1e-9)
    if not result.success:
        raise RuntimeError(result.message)
    inhibition = 1. - result.y/initial[:,None]
    if np.any(inhibition < -1e-8) or np.any(inhibition > ceiling(hours, reverse) + 1e-8):
        raise ArithmeticError("Signal outside admissible range")
    return inhibition


def main():
    p = model()
    hours = np.array([.25,.5,1.,2.,4.,8.,12.,24.])
    rows = []
    for speed in (1., 6., 24.):
        for free in (.0,.04,.15,5.):
            for immediate in (False,True):
                y = signal(p, free, hours, speed, immediate)
                for j, h in enumerate(hours):
                    rows.append(dict(elapsed_h=h, bath_free_umol_L=free, rate_multiplier=speed,
                                     equilibration="instantaneous" if immediate else "finite",
                                     low_HbF_inhibition=y[0,j], high_HbF_inhibition=y[1,j],
                                     saturating_ceiling=ceiling(h,p["inj.kr"]*speed)))
    pd.DataFrame(rows).to_csv(LAB/"kinetic_sensitivity.csv", index=False)
    goals = np.array([.10,.25,.50,.75,.90])
    pd.DataFrame(dict(signal_reduction=goals, minimum_removal_per_day=-6*np.log1p(-goals))).to_csv(
        LAB/"four_hour_bounds.csv", index=False)
    print("Four-hour maximum fractional reduction under immediate full inhibition",
          float(ceiling(4.,p["inj.kr"])))


if __name__ == "__main__":
    main()
