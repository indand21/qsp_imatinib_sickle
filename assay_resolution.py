"""Post-lock planning calculations, with no donor measurements or dosing advice."""
import json
from math import ceil

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import binom, chi2, nct, t

from band3_kinetics import ceiling, signal
from design_assay import LAB
from src.priors import SPEC
from src.publication_model import model


def joint_precision(enrolled, sd, probability, criteria):
    """Probability of both required coverage and sufficient interval precision.

    Assumes independent Bernoulli eligibility and normally distributed paired
    differences independent of eligibility. Conditional precision is integrated
    over the entire distribution of usable pairs.
    """
    if (not isinstance(enrolled, (int, np.integer)) or enrolled < 1 or
            not 0 < sd < np.inf or not 0 <= probability <= 1):
        raise ValueError("Invalid planning parameters")
    coverage = criteria["min_free_coverage"]
    width = criteria["target_halfwidth"]
    minimum = criteria["min_donors"]
    if not 0 < coverage <= 1 or not 0 < width < np.inf or minimum < 3:
        raise ValueError("Invalid design criteria")
    required = max(minimum, ceil(coverage * enrolled))
    m = np.arange(required, enrolled + 1)
    df = m - 1
    retain = binom.pmf(m, enrolled, probability)
    adequate = chi2.cdf(df * m * (width/(sd*t.ppf(.975, df)))**2, df)
    return dict(enrolled=enrolled, paired_sd=sd, usability=probability,
                required_pairs=required, target_halfwidth=width,
                probability_coverage=float(binom.sf(required - 1, enrolled, probability)),
                probability_coverage_and_width=float(np.dot(retain, adequate)))


def four_hour_change(q, inputs, free, speed=1., immediate=False, nodes=96, hours=4.):
    """Closed integrating factor with Gauss–Legendre quadrature over time.

    If Y=1-P/P(0), initial equilibrium gives Y'=k_r E-(k_f+k_r-k_f E)Y.
    Both HbF classes share the same exposure and differ in the forward rate.
    Rows give parameter draws, not donors. Returns rows by two cell classes.
    """
    K, Emax, ec50 = (np.asarray(inputs[name], float)[:, None] for name in ("K", "emax", "ec50"))
    if not (len(K) and np.isfinite([K, Emax, ec50]).all() and (K > 0).all() and
            (ec50 > 0).all() and ((Emax >= 0) & (Emax <= 1)).all() and
            0 <= free < np.inf and 0 < hours <= 24 and 0 < speed < np.inf and nodes >= 8):
        raise ValueError("Invalid kinetic inputs")
    end = hours / 24.
    x, w = np.polynomial.legendre.leggauss(nodes)
    u = (x + 1.) / 2.
    time, weights = end * u**2, end * u * w
    remaining = end - time
    z = K * free
    r = speed * q["inj.kr"]
    f = speed * q["inj.kp"] * q["inj.s_base"] * np.array([1., 1. - q["inj.hbf_prot"]])
    k = q["rbc.ke"]
    if immediate:
        engagement = Emax * z / (ec50 + z)
        integral = engagement * remaining
    else:
        exposed = z * -np.expm1(-k * time)
        terminal = z * -np.expm1(-k * end)
        engagement = Emax * exposed / (ec50 + exposed)
        integral = Emax / (ec50 + z) * (z * remaining - ec50/k *
                      np.log1p((terminal - exposed)/(ec50 + exposed)))
    y = np.column_stack([np.sum(r * engagement * weights * np.exp(
          -(a+r)*remaining + a * integral), axis=1) for a in f])
    if (not np.isfinite(y).all() or np.any(y < -1e-12)
            or np.any(y > ceiling(hours, r) + 1e-12)):
        raise ArithmeticError("Kinetic limit violated")
    return y


def response_table(primary, q, settings):
    sample = primary[primary.arm == "primary_addon"]
    if (len(sample) != 2400 or sample.duplicated(["batch", "draw"]).any() or
            set(sample.variant) != {"reference"}):
        raise ValueError("Expected exactly 2,400 reference pairs")
    typical = pd.DataFrame([dict(K=q["rbc.K"], emax=q["mem.emax"], ec50=q["mem.ec50"])])
    extreme = pd.DataFrame([dict(K=SPEC["rbc.K"][2], emax=SPEC["mem.emax"][2],
                                 ec50=SPEC["mem.ec50"][1])])
    table = pd.concat([typical, extreme, sample[["K", "emax", "ec50"]]], ignore_index=True)
    records = []
    hours = settings["time_h"]
    for free in [settings["reference_free_umol_L"], 5.]:
        for speed in (1., 6.):
            for instant in (False, True):
                y = four_hour_change(q, table, free, speed, instant, hours=hours)
                fine = four_hour_change(q, table, free, speed, instant, nodes=192, hours=hours)
                reference = signal(q, free, [hours], speed, instant)[:, 0]
                corner = signal({**q, "rbc.K": extreme.K.item(), "mem.emax": extreme.emax.item(),
                                 "mem.ec50": extreme.ec50.item()}, free, [hours], speed, instant)[:, 0]
                integration_diff = float(np.max(np.abs(y - fine)))
                radau_diff = float(np.max(np.abs(y[:2] - np.vstack([reference, corner]))))
                if integration_diff > 1e-10 or radau_diff > 1e-9:
                    raise ArithmeticError("Disagreement between kinetic checks")
                # Y' <= r E(t). For a fixed bath E is increasing and concave,
                # so the time average is bounded above by E at the midpoint.
                half_bath = extreme.K.item() * free
                if not instant:
                    half_bath *= -np.expm1(-q["rbc.ke"] * hours/48.)
                max_mid = extreme.emax.item() * half_bath / (extreme.ec50.item() + half_bath)
                analytic = min(ceiling(hours, q["inj.kr"] * speed), q["inj.kr"] * speed * hours/24. * max_mid)
                if np.any(y[2:] > y[1]+1e-10) or np.any(y[1] > analytic + 1e-10):
                    raise ArithmeticError("Draw exceeds the parameter range bound")
                for j, group in enumerate(["low", "high"]):
                    changes = y[2:, j]
                    lo, mid, hi = np.quantile(changes, [.025, .5, .975])
                    records.append(dict(
                        hours=hours, free_umol_L=free, rate_multiplier=speed,
                        equilibration="instantaneous" if instant else "finite", hbF_class=group,
                        reference_fraction=y[0, j], draws=len(changes), draw_p025=lo, median=mid,
                        draw_p975=hi, maximum=changes.max(), margin=settings["min_inhibition"],
                        above_margin=int((changes > settings["min_inhibition"]).sum()),
                        analytic_upper_bound=analytic, parameter_corner=y[1, j],
                        complete_block_limit=ceiling(hours, q["inj.kr"]*speed),
                        max_quadrature_error=integration_diff, reference_solver_error=radau_diff))
    return pd.DataFrame(records)


def effect_scale(n, sd, signal_change, margin, target=.8):
    """Illustrative one-matrix lower limit. No coverage or selection model here."""
    if (n < 3 or not isinstance(n, (int, np.integer)) or not 0 < sd < np.inf or
            not np.isfinite([signal_change, margin]).all() or not .025 < target < 1.):
        raise ValueError("Invalid assumptions for a two-sided 95% interval")
    cutoff = t.ppf(.975, n-1)
    def chance(z):
        return nct.sf(cutoff, n-1, z)
    z = brentq(lambda x: chance(x) - target, 0., 25.)
    return dict(evaluable=n, assumed_single_matrix_sd=sd, margin=margin,
                probability_target=target, mean_required=margin + z * sd/np.sqrt(n),
                reference_signal=signal_change,
                probability_lower_bound_above_margin=chance((signal_change-margin)*np.sqrt(n)/sd))


def main():
    criteria = json.loads((LAB / "criteria.json").read_text(encoding="utf-8"))
    source = pd.read_csv(LAB.parent / "results" / "primary.csv", float_precision="round_trip")
    estimates = response_table(source, model(), criteria)
    estimates.to_csv(LAB / "response_scale.csv", index=False)
    precision = pd.DataFrame([joint_precision(n, sd, u, criteria)
                              for n in range(6, 81) for sd in (.1, .15, .2, .25, .3)
                              for u in (.75, .85, .95)])
    precision.to_csv(LAB / "joint_precision.csv", index=False)
    scale = estimates.iloc[0].reference_fraction
    sensitivity = pd.DataFrame([effect_scale(n, sd, scale, m)
                                for n in (7, 8, 22, 24) for sd in (.02, .05, .10, .20)
                                for m in (0., criteria["min_inhibition"])])
    sensitivity.to_csv(LAB / "single_matrix_scale.csv", index=False)
    print(estimates[["free_umol_L", "rate_multiplier", "equilibration", "hbF_class",
                     "reference_fraction", "median", "draw_p975", "above_margin"]].to_string(index=False))
    print(precision.query("enrolled in [8, 29, 30, 35, 40] and paired_sd==0.20 and usability==0.85")
          .to_string(index=False))
    print(sensitivity.query("evaluable==8 and assumed_single_matrix_sd==0.05").to_string(index=False))


if __name__ == "__main__":
    main()
