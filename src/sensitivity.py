"""
Global sensitivity analysis, Value of Information (VOI), conditional summaries
and partially pooled subgroup analysis (proposal pp. 11-12):
  1. Morris elementary-effects screening (SALib) for independent inputs
  2. Shapley decomposition of predictive R² for correlated parameter groups
  3. Exploratory EVPI / EVPPI and summaries of draws meeting each criterion
  4. Hierarchical partial-pooling subgroup analysis (HbF, eGFR, prior VOCs,
     baseline ANC, HbSS vs HbSbeta0) with rank-stability assessment
"""
import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.spatial.distance import cdist, pdist, squareform
from SALib.sample import morris as morris_sample
from SALib.analyze import morris as morris_analyze
from itertools import permutations
from . import endpoints, priors as PR, scenarios as SC, simulate as SIM

# Compatibility shim for SALib on NumPy >= 2.0 (where np.NAN was removed)
if not hasattr(np, "NAN"):
    np.NAN = np.nan


# ------------------------------------------------------------ 1. Morris Screening
MORRIS_PARAMS = [
    ("mem.emax",      [0.0, 1.0],             False),
    ("mem.ec50",      [np.log(0.2), np.log(20.0)], True),
    ("rbc.K",         [np.log(0.5), np.log(20.0)], True),
    ("ev.beta_S",     [-0.20, 0.80],          False),
    ("ev.beta_D_ratio",[0.40, 1.20],          False),
    ("anc.supp_im",   [0.70, 1.00],           False),
    ("plt.supp_im",   [0.80, 1.00],           False),
    ("ery.supp_im",   [0.85, 1.00],           False),
    ("marrow.omega",  [-0.40, 1.00],          False),
    ("im.fu",         [np.log(0.025), np.log(0.10)], True),
    ("__im_cl_scale", [np.log(0.50), np.log(2.00)],  True),
    ("hu.cl",         [np.log(6.3), np.log(11.2)],   True),
]


def run_morris_screening(pop, base_p, weeks=52, n_trajectories=16, seed=20261240, n_jobs=1):
    """SALib Morris elementary effects for rate ratio and excess hematologic risk."""
    from joblib import Parallel, delayed

    problem = {
        "num_vars": len(MORRIS_PARAMS),
        "names": [m[0] for m in MORRIS_PARAMS],
        "bounds": [m[1] for m in MORRIS_PARAMS],
    }
    X = morris_sample.sample(problem, N=n_trajectories, num_levels=6, seed=seed)

    # Fixed streams so elementary effects reflect pure parameter sensitivity
    n = pop["wt"].size
    streams = SIM.make_streams(n, weeks * 7, np.random.default_rng(seed + 77))
    pre_ex = ((pop["anc"] < base_p["sig.anc"]) | (pop["plt"] < base_p["sig.plt"])
              | (pop["hb"] < base_p["sig.hb"])
              | ((pop["retic"] < base_p["sig.retic"]) & (pop["hb"] < base_p["sig.hb_for_retic"])))
    inc = ~pre_ex

    def eval_point(row_vec):
        p = dict(base_p)
        cl_scale = 1.0
        bd_ratio = 0.8
        for (name, _, is_log), val in zip(MORRIS_PARAMS, row_vec):
            v = float(np.exp(val)) if is_log else float(val)
            if name == "__im_cl_scale":
                cl_scale = v
            elif name == "ev.beta_D_ratio":
                bd_ratio = v
            else:
                p[name] = v
        p["ev.beta_D"] = bd_ratio * p["ev.beta_S"]
        p, _ = SC.apply_overrides(p, SC.SCENARIOS["combined"]["overrides"])
        b = SIM.baseline(pop, p, p["des.hu_mgkg"])
        s0, _ = SIM.susceptibility(b, b["init"]["R_low"], b["init"]["R_high"])
        hb0 = b["init"]["R_low"] + b["init"]["R_high"]
        d0 = (b["init"]["D_low"] * b["init"]["R_low"] + b["init"]["D_high"] * b["init"]["R_high"]) / hb0
        bstats = {"s_mean": s0, "d_mean": d0,
                  "s_sd": max(float(s0.std()), 0.05), "d_sd": max(float(d0.std()), 0.02)}

        t0 = SIM.exposure_tables(pop, p, 0.0, 24.0, cl_scale)
        t1 = SIM.exposure_tables(pop, p, 100.0, 12.0, cl_scale)
        r0 = SIM.simulate_arm(pop, p, b, t0, streams, weeks=weeks,
                              baseline_stats=bstats, include_mortality=True)
        r1 = SIM.simulate_arm(pop, p, b, t1, streams, weeks=weeks,
                              baseline_stats=bstats, include_mortality=True)

        rate0 = float(r0["events"].sum() / r0["person_years"].sum())
        rate1 = float(r1["events"].sum() / r1["person_years"].sum())
        rr = rate1 / max(rate0, 1e-9)
        exc_pp = 100.0 * (endpoints.signal_risk(r1, inc) - endpoints.signal_risk(r0, inc))
        return rr, exc_pp

    if n_jobs > 1:
        outs = Parallel(n_jobs=n_jobs, prefer="processes")(delayed(eval_point)(row) for row in X)
    else:
        outs = [eval_point(row) for row in X]

    Y_rr = np.array([o[0] for o in outs], dtype=float)
    Y_pp = np.array([o[1] for o in outs], dtype=float)

    rows = []
    for outcome_name, Y in (("rate_ratio", Y_rr), ("excess_signal_pp", Y_pp)):
        si = morris_analyze.analyze(problem, X, Y, num_levels=6, seed=seed)
        for i, name in enumerate(problem["names"]):
            rows.append(dict(
                outcome=outcome_name,
                parameter=name,
                mu=float(si["mu"][i]),
                mu_star=float(si["mu_star"][i]),
                mu_star_conf=float(si["mu_star_conf"][i]),
                sigma=float(si["sigma"][i]),
            ))
    df = pd.DataFrame(rows).sort_values(["outcome", "mu_star"], ascending=[True, False])
    return df


# ------------------------------------------------------------ 2. Shapley Effects
SHAPLEY_GROUPS = {
    "Free exposure (CL, fu, HU_CL)":     ["im_cl_scale", "fu", "hu_cl"],
    "Red-cell engagement (K, Emax, EC50)": ["K", "emax", "ec50"],
    "Biomarker-to-VOC link (beta_S, beta_D)": ["beta_S", "beta_D"],
    "Marrow toxicity (supp_im, omega)":  ["anc_supp_im", "plt_supp_im", "ery_supp_im", "omega"],
}


def _group_inputs(frame, cols):
    X = frame[cols].to_numpy(dtype=float, copy=True)
    for j, c in enumerate(cols):
        if c in ("ec50", "K", "fu", "im_cl_scale", "hu_cl"):
            X[:, j] = np.log(np.maximum(X[:, j], 1e-9))
    return X


_KERNEL_GRID = [(bw, ridge) for bw in (0.5, 1.5, 4.0) for ridge in (0.01, 0.1, 1.0)]


def _kernel_predict(X, y, train, validation, grid):
    """One column of held-out predictions per kernel bandwidth and penalty."""
    scale = np.maximum(X[train].std(axis=0), 1e-9)
    xt = X[train] / scale
    d = pdist(xt, metric="sqeuclidean")
    center = y[train].mean()
    if not np.any(d > 0):
        return np.full((len(validation), len(grid)), center)
    med = np.median(d[d > 0])
    dt = squareform(d)
    dv = cdist(X[validation] / scale, xt, metric="sqeuclidean")
    predictions = []
    for bw, ridge in grid:
        width = 2.0 * bw * med
        K = np.exp(-dt / width)
        K.flat[::len(train) + 1] += ridge
        coeff = solve(K, y[train] - center, assume_a="pos")
        predictions.append(center + np.exp(-dv / width) @ coeff)
    return np.column_stack(predictions)


def _fit_conditional_r2(X_df, cols, y):
    """Estimate predictive R² using nested CV against a training-mean baseline.

    A subset that does no better than the baseline receives zero skill. Model
    selection, feature scaling and mean estimation use only training data.
    """
    y = np.asarray(y, float)
    if not cols or len(y) < 5 or np.var(y) < 1e-12:
        return 0.0
    X = _group_inputs(X_df, cols)
    indices = np.arange(len(y))
    predicted, baseline = np.empty_like(y), np.empty_like(y)
    for val in np.array_split(indices, 5):
        train = np.setdiff1d(indices, val)
        baseline[val] = y[train].mean()
        errors = np.zeros(len(_KERNEL_GRID))
        for inner in np.array_split(train, 3):
            tr = np.setdiff1d(train, inner)
            pred = _kernel_predict(X, y, tr, inner, _KERNEL_GRID)
            errors += np.sum((pred - y[inner, None])**2, axis=0)
        best = _KERNEL_GRID[np.argmin(errors)]
        predicted[val] = _kernel_predict(X, y, train, val, [best])[:, 0]
    sst = np.sum((y - baseline)**2)
    return max(0.0, float(1.0 - np.sum((y - predicted)**2) / sst))


def compute_shapley_effects(draw_df, scenario="combined", arm="primary_addon"):
    """Decompose held-out R² over all permutations of the parameter groups.

    Negative contributions can arise from finite-sample prediction error.
    Preserve them so the contributions sum to the full model score. Shares
    are undefined for a model with zero skill. This is an exploratory measure
    of predictive performance, with no causal interpretation.
    """
    g = draw_df[(draw_df["scenario"] == scenario) & (draw_df["arm"] == arm)].copy()
    g["meets_both"] = ((g["rate_ratio"] <= 0.75) & (g["excess_signal_pp"] <= 5.0)).astype(float)

    group_names = list(SHAPLEY_GROUPS.keys())
    m = len(group_names)
    rows = []

    for outcome in ("rate_ratio", "excess_signal_pp", "meets_both"):
        y = g[outcome].values
        # Cache each subset's cross-validated predictive score.
        cache = {}
        for mask in range(1 << m):
            cols = []
            for j in range(m):
                if mask & (1 << j):
                    cols.extend(SHAPLEY_GROUPS[group_names[j]])
            cache[mask] = _fit_conditional_r2(g, cols, y)

        sh = np.zeros(m)
        negative = np.zeros(m)
        perms = list(permutations(range(m)))
        for perm in perms:
            cur = 0
            for j in perm:
                nxt = cur | (1 << j)
                delta = cache[nxt] - cache[cur]
                sh[j] += delta
                negative[j] += delta < 0
                cur = nxt
        sh /= len(perms)
        tot = cache[(1 << m) - 1]

        for j, gname in enumerate(group_names):
            rows.append(dict(
                scenario=scenario, arm=arm, outcome=outcome,
                group=gname,
                shapley_r2=float(sh[j]),
                shapley_share_pct=100.0 * float(sh[j]) / tot if tot > 0 else np.nan,
                total_explained_r2=float(tot),
                negative_increment_fraction=float(negative[j] / len(perms)),
            ))
    return pd.DataFrame(rows).sort_values(["outcome", "shapley_r2"], ascending=[True, False])


# ------------------------------------------------------------ 3. VOI & Reversal
def compute_voi_and_reversals(draw_df, scenario="combined", arm="primary_addon",
                              rr_target=0.75, pp_ceiling=5.0, *, width_scale=1.0, penalty=25.):
    """Exploratory utility EVPI/EVPPI and summaries conditional on draw outcomes.

    Utility compares the add-on against zero incremental net benefit. This
    analysis uses a hypothetical penalty of 25 crises/100 person-years per
    excess percentage point above the ceiling. The 50% and 80% probability
    rules are separate diagnostics. Conditional medians are descriptive
    and do not establish potency or toxicity thresholds.
    """
    if width_scale <= 0 or penalty < 0:
        raise ValueError("Kernel width scale must be positive and penalty nonnegative")
    g = draw_df[(draw_df["scenario"] == scenario) & (draw_df["arm"] == arm)].copy()
    n = len(g)
    if n < 2:
        raise ValueError("At least two draws are needed for leave-one-out VOI")
    joint_ok = ((g["rate_ratio"] <= rr_target) & (g["excess_signal_pp"] <= pp_ceiling)).values.astype(float)
    base_prob = float(joint_ok.mean())

    # Net benefit utility (crises avoided/100py minus 25 crises-equivalent penalty per pp over ceiling)
    nb = (g["events_avoided_per_100py"].values
          - penalty * np.maximum(g["excess_signal_pp"].values - pp_ceiling, 0.0))
    # Utility-only baseline action chooses the larger expected net benefit.
    evpi_nb = float(np.mean(np.maximum(nb, 0.0)) - max(float(np.mean(nb)), 0.0))
    # Base binary decision (joint target >= 0.50 as a local threshold, and >= 0.80 proposal threshold)
    base_dec_80 = 1.0 if base_prob >= 0.80 else 0.0

    rows = []
    for gname, cols in SHAPLEY_GROUPS.items():
        X = _group_inputs(g, cols)
        X = (X - X.mean(axis=0)) / np.maximum(X.std(axis=0), 1e-9)
        sq = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=2)
        med_d2 = float(np.median(sq[sq > 0])) if np.any(sq > 0) else 1.0
        K_mat = np.exp(-sq / max(2.0 * med_d2 * width_scale, 1e-6))

        # Leave-one-out kernel regression for E[NB | X_G] and P(joint_ok | X_G)
        W = K_mat.copy()
        np.fill_diagonal(W, 0.0)
        W = W / np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
        e_nb_g = W @ nb
        p_ok_g = W @ joint_ok

        evppi_nb = float(np.mean(np.maximum(e_nb_g, 0.0)) - max(float(np.mean(nb)), 0.0))
        rev_rate_50 = float(np.mean((p_ok_g >= 0.50) != (base_prob >= 0.50)))
        rev_rate_80 = float(np.mean((p_ok_g >= 0.80) != bool(base_dec_80)))
        rev_nb_rate = float(np.mean((e_nb_g > 0.0) != (float(np.mean(nb)) > 0.0)))

        rows.append(dict(
            scenario=scenario, arm=arm, group=gname,
            base_joint_prob=base_prob,
            evpi_net_benefit_crises_100py=evpi_nb,
            evppi_net_benefit_crises_100py=max(0.0, evppi_nb),
            evppi_pct_of_evpi=100.0 * max(0.0, evppi_nb) / max(evpi_nb, 1e-9),
            decision_reversal_pct_at_p50=100.0 * rev_rate_50,
            decision_reversal_pct_at_p80=100.0 * rev_rate_80,
            net_benefit_reversal_pct=100.0 * rev_nb_rate,
            max_conditional_joint_prob=float(p_ok_g.max()),
        ))

    # Each subset is defined by one endpoint, irrespective of the other.
    ben_draws = g[g["rate_ratio"] <= rr_target]
    risk_draws = g[g["excess_signal_pp"] > pp_ceiling]
    conditional = dict(
        n_draws_meeting_benefit=int(len(ben_draws)),
        n_draws_exceeding_risk=int(len(risk_draws)),
        apparent_potency_K_over_EC50_median_all=float((g["K"] / g["ec50"]).median()),
        apparent_potency_K_over_EC50_median_for_benefit=(
            float((ben_draws["K"] / ben_draws["ec50"]).median()) if len(ben_draws) > 0 else np.nan
        ),
        red_cell_umol_median_for_benefit=(
            float(ben_draws["red_cell_umol"].median()) if len(ben_draws) > 0 else np.nan
        ),
        band3_inhibited_pct_median_for_benefit=(
            100.0 * float(ben_draws["membrane_effect"].median()) if len(ben_draws) > 0 else np.nan
        ),
        beta_S_median_for_benefit=(
            float(ben_draws["beta_S"].median()) if len(ben_draws) > 0 else np.nan
        ),
        anc_supp_im_median_when_risk_exceeded=(
            float(risk_draws["anc_supp_im"].median()) if len(risk_draws) > 0 else np.nan
        ),
        unbound_umol_median_when_risk_exceeded=(
            float(risk_draws["unbound_umol"].median()) if len(risk_draws) > 0 else np.nan
        ),
    )
    return pd.DataFrame(rows).sort_values("evppi_net_benefit_crises_100py", ascending=False), conditional


def utility_sensitivity(draw_df):
    """Post-hoc smoothing and utility sensitivity, combined primary schedule."""
    rows = []
    for scale in (.25, 1., 4.):
        for cost in (12.5, 25., 50.):
            v, _ = compute_voi_and_reversals(draw_df, width_scale=scale, penalty=cost)
            rows.append(v.assign(kernel_variance_scale=scale, penalty=cost))
    return pd.concat(rows, ignore_index=True)


# ------------------------------------------------------------ 4. Subgroups
def partial_pooling_subgroups(pop, base_p, weeks, seed, n_draws=40, n_jobs=1):
    """Continuous effect modifiers (tertiles) + genotype (HbSS vs HbSbeta0) with
    DerSimonian-Laird empirical-Bayes partial pooling and rank-stability metrics.
    """
    from joblib import Parallel, delayed

    strata = {}
    for name, v in (("HbF", pop["hbf"]), ("eGFR", pop["egfr"]),
                    ("prior VOCs", pop["prior_voc"].astype(float)), ("baseline ANC", pop["anc"])):
        q = np.percentile(v, [33.33, 66.67])
        grp = np.digitize(v, q)
        strata[name] = [(f"T{t+1}", grp == t) for t in (0, 1, 2)]
    strata["Genotype"] = [
        ("HbSS", pop["genotype"] == 0),
        ("HbSbeta0", pop["genotype"] == 1),
    ]

    def one_sg_draw(d):
        rng = np.random.default_rng(seed + d)
        theta = PR.draw(rng)
        cl_scale = theta.pop("__im_cl_scale")
        p = dict(base_p); p.update(theta)
        p, _ = SC.apply_overrides(p, SC.SCENARIOS["combined"]["overrides"])
        n, days = pop["wt"].size, weeks * 7
        streams = SIM.make_streams(n, days, np.random.default_rng(seed + d + 50_000))
        b = SIM.baseline(pop, p, p["des.hu_mgkg"])
        s0, _ = SIM.susceptibility(b, b["init"]["R_low"], b["init"]["R_high"])
        hb0 = b["init"]["R_low"] + b["init"]["R_high"]
        d0 = (b["init"]["D_low"] * b["init"]["R_low"] + b["init"]["D_high"] * b["init"]["R_high"]) / hb0
        bstats = {"s_mean": s0, "d_mean": d0,
                  "s_sd": max(float(s0.std()), 0.05), "d_sd": max(float(d0.std()), 0.02)}

        t0 = SIM.exposure_tables(pop, p, 0.0, 24.0, cl_scale)
        t1 = SIM.exposure_tables(pop, p, 100.0, 12.0, cl_scale)
        r0 = SIM.simulate_arm(pop, p, b, t0, streams, weeks=weeks,
                              baseline_stats=bstats, include_mortality=True)
        r1 = SIM.simulate_arm(pop, p, b, t1, streams, weeks=weeks,
                              baseline_stats=bstats, include_mortality=True)

        pre_ex = ((pop["anc"] < base_p["sig.anc"]) | (pop["plt"] < base_p["sig.plt"])
                  | (pop["hb"] < base_p["sig.hb"])
                  | ((pop["retic"] < base_p["sig.retic"]) & (pop["hb"] < base_p["sig.hb_for_retic"])))
        inc = ~pre_ex

        out = []
        for mod, pairs in strata.items():
            # Raw log-RR & sampling variance per stratum, then empirical-Bayes partial pooling
            y_raw, v_raw, abs_raw, pp_raw, ns = [], [], [], [], []
            for lab, m in pairs:
                e0 = float(r0["events"][m].sum()); py0 = float(r0["person_years"][m].sum())
                e1 = float(r1["events"][m].sum()); py1 = float(r1["person_years"][m].sum())
                rc = e0 / max(py0, 1e-6); ra = e1 / max(py1, 1e-6)
                lrr = np.log(max(ra, 1e-6) / max(rc, 1e-6))
                # Poisson/NB paired variance approximation (conservative unpaired upper bound)
                var_lrr = (1.0 / max(e0, 1.0)) + (1.0 / max(e1, 1.0))
                mi = m & inc
                exc = 100.0 * (endpoints.signal_risk(r1, mi) - endpoints.signal_risk(r0, mi))
                y_raw.append(lrr); v_raw.append(var_lrr)
                abs_raw.append(100.0 * (rc - ra)); pp_raw.append(exc); ns.append(int(m.sum()))

            y_raw = np.array(y_raw); v_raw = np.array(v_raw)
            w_fe = 1.0 / v_raw
            mu_fe = float(np.sum(w_fe * y_raw) / np.sum(w_fe))
            Q = float(np.sum(w_fe * (y_raw - mu_fe) ** 2))
            df_q = max(len(y_raw) - 1, 1)
            C_dl = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
            tau2 = max(0.0, (Q - df_q) / max(C_dl, 1e-9))
            w_re = 1.0 / (v_raw + tau2)
            mu_re = float(np.sum(w_re * y_raw) / np.sum(w_re))
            # Empirical Bayes shrinkage estimate
            shrink = tau2 / np.maximum(tau2 + v_raw, 1e-9)
            y_eb = mu_re + shrink * (y_raw - mu_re)

            for k, (lab, _) in enumerate(pairs):
                out.append(dict(
                    draw=d, modifier=mod, stratum=lab, n=ns[k],
                    raw_rr=float(np.exp(y_raw[k])),
                    pooled_rr=float(np.exp(y_eb[k])),
                    events_avoided_100py=float(abs_raw[k]),
                    excess_signal_pp=float(pp_raw[k]),
                ))
        return out

    if n_jobs > 1:
        nested = Parallel(n_jobs=n_jobs, prefer="processes")(delayed(one_sg_draw)(d) for d in range(n_draws))
    else:
        nested = [one_sg_draw(d) for d in range(n_draws)]
    df = pd.DataFrame([r for sub in nested for r in sub])

    # Summarize with 95% UIs and rank stability (Kendall's W across draws)
    summ_rows = []
    for mod, mg in df.groupby("modifier", sort=False):
        piv = mg.pivot(index="draw", columns="stratum", values="raw_rr")
        ranks = piv.rank(axis=1)
        m_k, k_s = ranks.shape
        if k_s >= 2 and m_k >= 2:
            R_j = ranks.sum(axis=0).values
            S_w = float(np.sum((R_j - R_j.mean()) ** 2))
            kendall_w = 12.0 * S_w / max(m_k ** 2 * (k_s ** 3 - k_s), 1e-9)
            top_counts = ranks.idxmin(axis=1).value_counts()
            top_stab = float(top_counts.iloc[0] / m_k)
        else:
            kendall_w, top_stab = np.nan, np.nan

        for strat, g in mg.groupby("stratum", sort=False):
            summ_rows.append(dict(
                modifier=mod, stratum=strat, n=int(g["n"].iloc[0]),
                raw_rr_median=float(np.median(g["raw_rr"])),
                raw_rr_lo=float(np.percentile(g["raw_rr"], 2.5)),
                raw_rr_hi=float(np.percentile(g["raw_rr"], 97.5)),
                pooled_rr_median=float(np.median(g["pooled_rr"])),
                pooled_rr_lo=float(np.percentile(g["pooled_rr"], 2.5)),
                pooled_rr_hi=float(np.percentile(g["pooled_rr"], 97.5)),
                avoided_100py_median=float(np.median(g["events_avoided_100py"])),
                avoided_100py_lo=float(np.percentile(g["events_avoided_100py"], 2.5)),
                avoided_100py_hi=float(np.percentile(g["events_avoided_100py"], 97.5)),
                excess_pp_median=float(np.median(g["excess_signal_pp"])),
                rank_kendall_w=float(kendall_w),
                top_rank_stability_pct=100.0 * float(top_stab),
            ))
    return pd.DataFrame(summ_rows)
