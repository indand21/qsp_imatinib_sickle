"""
Clinical trial sample-size and power simulation (proposal p. 13):
  - 52-week 1:1 double-blind randomized trial on stable hydroxyurea
  - Negative binomial VOC counts with fixed dispersion and independent dropout
  - Each participant can complete follow-up regardless of recruitment date.
    No calendar-time recruitment constraint or joint safety criterion is modeled.
  - 50 to 400 participants per arm across null (0%) and 15%, 25%, 35% reductions
  - 5,000 replicates per design, two-sided alpha = 0.05, target 80% power
  - Exact binomial 95% Monte Carlo intervals around power and false-positive rates,
    plus explicit infeasibility flags if no tested sample size reaches 80% power.
"""
import numpy as np
import pandas as pd
from scipy import stats


def _log_rate_variance(counts, followup):
    """Arm rates and robust variances of their logarithms, one row per trial.

    The estimator is sum(Y)/sum(T). The first-order influence of each
    independent participant on its logarithm is (Y - rate*T)/mean(Y).
    Use its sample variance divided by arm size, allowing variable follow-up.
    A zero total count makes the log rate undefined.
    """
    n = counts.shape[1]
    total = counts.sum(axis=1, dtype=float)
    rate = total / followup.sum(axis=1)
    residuals = counts - rate[:, None] * followup
    var = np.divide(
        n / (n - 1) * np.sum(residuals**2, axis=1), total**2,
        out=np.full_like(total, np.nan), where=total > 0,
    )
    return rate, var


def _simulate_nb_design(n_per_arm, rate_ctrl, rr_true, shape_k, dropout,
                        n_reps=5000, alpha=0.05, seed=20261250):
    """Vectorized 5,000-replicate 1:1 negative binomial 52-week RCT power simulation.

    Generate gamma-Poisson counts, then compare aggregate rates by a two-sided
    robust log-rate Wald test with approximate Welch-Satterthwaite degrees of
    freedom. The test does not use the known simulation dispersion. Trials
    without events in either arm or without estimable variance count as
    non-rejections. This approximation is intended for frequent events.
    """
    if n_per_arm < 2 or n_reps < 1 or min(rate_ctrl, rr_true, shape_k) <= 0:
        raise ValueError("Require >=2 per arm, positive replicates, rates and shape")
    if not (0 <= dropout <= 1 and 0 < alpha < 1):
        raise ValueError("Require dropout in [0,1] and alpha in (0,1)")
    rng = np.random.default_rng(seed)

    # Batch to keep peak memory < 150 MB even at n_per_arm = 400, n_reps = 5000
    batch = 500
    rejects = 0
    done = 0
    rate_trt = rate_ctrl * rr_true

    while done < n_reps:
        b = min(batch, n_reps - done)
        # Approximate 52 weeks as 1 year. Withdrawal times are uniform on
        # [0,1] with a floor at 0.10, mirroring the model's 36-day minimum.
        t0 = np.where(rng.random((b, n_per_arm)) < dropout,
                      np.clip(rng.random((b, n_per_arm)), 0.10, 1.0), 1.0)
        t1 = np.where(rng.random((b, n_per_arm)) < dropout,
                      np.clip(rng.random((b, n_per_arm)), 0.10, 1.0), 1.0)

        # Gamma-Poisson draws (dispersion alpha_nb = 1 / shape_k)
        u0 = rng.gamma(shape_k, 1.0 / shape_k, size=(b, n_per_arm))
        u1 = rng.gamma(shape_k, 1.0 / shape_k, size=(b, n_per_arm))
        y0 = rng.poisson(rate_ctrl * u0 * t0)
        y1 = rng.poisson(rate_trt * u1 * t1)

        rate0, v0 = _log_rate_variance(y0, t0)
        rate1, v1 = _log_rate_variance(y1, t1)
        valid = np.isfinite(v0 + v1) & ((v0 + v1) > 0)
        v = (v0 + v1)[valid]
        df = (n_per_arm - 1) * v**2 / (v0[valid]**2 + v1[valid]**2)
        t_stat = np.abs(np.log(rate1[valid] / rate0[valid])) / np.sqrt(v)
        rejects += int((2.0 * stats.t.sf(t_stat, df) < alpha).sum())
        done += b

    p_hat = rejects / float(n_reps)
    # Exact Clopper-Pearson binomial 95% Monte Carlo CI
    ci_lo = float(stats.beta.ppf(0.025, rejects, n_reps - rejects + 1)) if rejects > 0 else 0.0
    ci_hi = float(stats.beta.ppf(0.975, rejects + 1, n_reps - rejects)) if rejects < n_reps else 1.0
    return p_hat, ci_lo, ci_hi, rejects


def run_trial_power_grid(rate_ctrl, shape_k, dropout, n_reps=5000, seed=20261250):
    """Run full 50-400/arm x (null, 15%, 25%, 35% reduction) trial power grid."""
    sizes = [50, 100, 150, 200, 250, 300, 350, 400]
    reductions = [(0, 1.00), (15, 0.85), (25, 0.75), (35, 0.65)]
    rows = []
    idx = 0
    for red_pct, rr in reductions:
        for n_arm in sizes:
            p_hat, lo, hi, rej = _simulate_nb_design(
                n_arm, rate_ctrl, rr, shape_k, dropout,
                n_reps=n_reps, alpha=0.05, seed=seed + idx * 31
            )
            idx += 1
            rows.append(dict(
                reduction_pct=red_pct,
                true_rr=rr,
                n_per_arm=n_arm,
                total_n=2 * n_arm,
                replicates=n_reps,
                rejections=rej,
                power_or_type1=p_hat,
                mc_ci95_lo=lo,
                mc_ci95_hi=hi,
                meets_80pct_power=bool(p_hat >= 0.80) if red_pct > 0 else np.nan,
                feasible_within_400_arm=pd.NA,  # updated per effect below
            ))
    df = pd.DataFrame(rows)
    for red_pct, _ in reductions:
        if red_pct != 0:
            ok = bool(df.loc[df["reduction_pct"] == red_pct, "meets_80pct_power"].any())
            df.loc[df["reduction_pct"] == red_pct, "feasible_within_400_arm"] = ok
    return df
