"""Post-simulation diagnostics for uncertainty and evidence adequacy."""
import numpy as np
import pandas as pd
from scipy.stats import binom, binomtest
from .scenarios import ARMS, SCENARIOS


def median_interval(x):
    """Distribution-free 95% Monte Carlo interval using order statistics."""
    values = np.sort(np.asarray(x, float))
    k = int(binom.ppf(.025, len(values), .5))
    if k == 0:
        return np.nan, np.nan
    return values[k-1], values[-k]


def precision_table(draws, rr=.75, pp=5.):
    """Simulation error conditional on the assumed model and stored posterior."""
    rows = []
    for (sc, arm), g in draws.groupby(["scenario", "arm"], sort=False):
        if arm == "control":
            continue
        if g.draw.duplicated().any() or not np.isfinite(g[["rate_ratio", "excess_signal_pp"]]).all().all():
            raise ValueError(f"Invalid or duplicate primary draws for {sc}, {arm}")
        success = (g.rate_ratio <= rr) & (g.excess_signal_pp <= pp)
        n, k = len(g), int(success.sum())
        ci = binomtest(k, n).proportion_ci(method="exact")
        rr_lo, rr_hi = median_interval(g.rate_ratio)
        pp_lo, pp_hi = median_interval(g.excess_signal_pp)
        rows.append(dict(scenario=sc, arm=arm, n=n, joint_hits=k, joint_fraction=k/n,
                         joint_mc_lo=ci.low, joint_mc_hi=ci.high,
                         rr_median_mc_lo=rr_lo, rr_median_mc_hi=rr_hi,
                         excess_median_mc_lo=pp_lo, excess_median_mc_hi=pp_hi))
    return pd.DataFrame(rows)


def scenario_screen(precision, threshold=.8):
    """Screen each regimen across all structures without scenario weights.

    No supported subset has been established. Keep every unresolved model
    in this conservative screen. It cannot authorize a study on its own.
    """
    table = precision.pivot(index="arm", columns="scenario", values="joint_fraction")
    table = table.reindex(index=[a for a in ARMS if a != "control"], columns=list(SCENARIOS))
    return pd.DataFrame(dict(
        minimum=table.min(axis=1, skipna=False), maximum=table.max(axis=1, skipna=False),
        complete=table.notna().all(axis=1), all_reach_threshold=table.ge(threshold).all(axis=1)
    )).reset_index()


def calibration_check(posterior, seed, n_rep=2000, n_trial=40):
    """Replicate finite SUSTAIN-like HU subgroups with fresh random numbers.

    Uses the calibration approximation. The model fitting step instead
    keeps large common random streams fixed for numerical stability.
    """
    rng = np.random.default_rng(seed)
    selected = rng.integers(len(posterior), size=n_rep)
    rows = []
    for i in selected:
        lam, shape, dropout = posterior[i]
        kept = []
        while len(kept) < n_trial:
            rates = lam * rng.gamma(shape, 1 / shape, size=5 * n_trial)
            history = rng.poisson(rates)
            kept.extend(rates[(history >= 2) & (history <= 10)])
        t = np.where(rng.random(n_trial) < dropout, np.clip(rng.random(n_trial), .10, .98),
                     np.clip(rng.normal(1., .03, size=n_trial), .90, 1.08))
        y = rng.poisson(np.asarray(kept[:n_trial]) * t) / t
        rows.append(np.percentile(y, [25, 50, 75]))
    return pd.DataFrame(rows, columns=["q1", "median", "q3"])
