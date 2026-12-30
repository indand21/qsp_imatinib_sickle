"""
Virtual adult SCA population generator and cohort builders.

Samples joint physiological distributions of age (18-65), sex, genotype (HbSS /
HbSbeta0), weight, eGFR, HbF, hemoglobin, MCV, reticulocytes, ANC, platelets,
AGP, and gamma frailty via a Gaussian copula, enforces physiological consistency
rejection rules (recording exclusions), stabilizes patients on hydroxyurea, and
applies trial-specific crisis eligibility rules.
"""
import numpy as np
from scipy import stats, optimize

# Marginal distributions: name -> (kind, loc, scale_or_cv, lo, hi)
MARGINALS = {
    "age":    ("norm",    32.0,  10.0,  18.0,  65.0),
    "wt":     ("lognorm", 61.0,  0.18,  38.0, 115.0),   # Pressiat 2021 mean 61 kg / Paule 60 kg
    "egfr":   ("norm",   118.0,  30.0,  35.0, 200.0),   # Pressiat 2021 adult SCD renal spectrum
    "hbf":    ("lognorm",  9.5,  0.55,   1.5,  32.0),   # Adults on stable HU (Paule/SUSTAIN)
    "hb":     ("norm",     8.8,  1.15,   5.5,  12.5),   # Paule 2011 Table 3 baseline/on-HU
    "mcv":    ("norm",   102.0,  11.0,  72.0, 132.0),   # Adults on stable HU (Paule: 90->111 fL)
    "retic":  ("lognorm",175.0,  0.40,  45.0, 480.0),   # 10^9/L
    "anc":    ("lognorm",  5.2,  0.35,   1.8,  16.0),   # 10^9/L (adults on HU)
    "plt":    ("lognorm",325.0,  0.35,  90.0, 850.0),   # 10^9/L (Paule 6mo median 316)
    "agp":    ("lognorm",  1.10, 0.35,  0.40,   3.2),   # g/L acute-phase protein in SCA
}
ORDER = list(MARGINALS) + ["frailty"]

# Assumed correlations of latent Gaussian variables, before eligibility selection.
CORR_PAIRS = {
    ("age", "egfr"):     -0.35,   # eGFR declines with age in adult SCA
    ("age", "wt"):        0.15,
    ("wt", "egfr"):       0.10,
    ("hbf", "hb"):        0.35,
    ("hbf", "mcv"):       0.45,
    ("hbf", "frailty"):  -0.30,
    ("hb", "retic"):     -0.45,
    ("hb", "frailty"):   -0.25,
    ("agp", "frailty"):   0.25,
    ("anc", "plt"):       0.30,
    ("retic", "frailty"): 0.20,
}


def correlation_matrix():
    n = len(ORDER)
    c = np.eye(n)
    idx = {k: i for i, k in enumerate(ORDER)}
    for (a, b), r in CORR_PAIRS.items():
        c[idx[a], idx[b]] = c[idx[b], idx[a]] = r
    w, v = np.linalg.eigh(c)
    w = np.clip(w, 1e-6, None)
    c = v @ np.diag(w) @ v.T
    d = np.sqrt(np.diag(c))
    return c / np.outer(d, d)


def _marginal(u, name, overrides=None):
    kind, loc, sc, lo, hi = (overrides or {}).get(name, MARGINALS[name])
    if kind == "lognorm":
        sigma = np.sqrt(np.log(1.0 + sc ** 2))
        x = loc * np.exp(sigma * stats.norm.ppf(u))
    else:
        x = loc + sc * stats.norm.ppf(u)
    return np.clip(x, lo, hi)


def draw_covariates(n, rng, frailty_shape, marginal_overrides=None, hbss_only=False):
    """Gaussian copula draw of demographics, labs, and gamma frailty."""
    c = correlation_matrix()
    z = rng.multivariate_normal(np.zeros(len(ORDER)), c, size=n, method="cholesky")
    u = stats.norm.cdf(z)
    out = {name: _marginal(u[:, i], name, marginal_overrides) for i, name in enumerate(MARGINALS)}
    out["frailty"] = stats.gamma.ppf(
        np.clip(u[:, ORDER.index("frailty")], 1e-6, 1.0 - 1e-6),
        a=frailty_shape, scale=1.0 / frailty_shape)
    out["sex"] = (rng.random(n) < 0.50).astype(np.int64)      # 0=male, 1=female
    # Weight mild sexual dimorphism (~5% lower in women, preserving mean)
    out["wt"] = np.clip(out["wt"] * np.where(out["sex"] == 1, 0.96, 1.04), 38.0, 120.0)
    # Genotype: 92% HbSS (0), 8% HbSbeta0 (1); HbSbeta0 has lower MCV
    out["genotype"] = (rng.random(n) < 0.08).astype(np.int64)
    if hbss_only:
        out["genotype"].fill(0)
    out["mcv"] = np.where(out["genotype"] == 1, np.clip(out["mcv"] - 14.0, 65.0, 115.0), out["mcv"])
    return out


def physiological_filter(d):
    """Reject physiologically inconsistent profiles and log exclusion counts."""
    n = d["wt"].size
    reasons = {
        "severe_renal_egfr_lt_45": d["egfr"] < 45.0,
        "severe_anemia_hb_lt_5.8": d["hb"] < 5.8,
        "inconsistent_high_hb_and_high_retic": (d["hb"] > 11.5) & (d["retic"] > 350.0),
        "baseline_severe_neutropenia": d["anc"] < 1.5,
        "baseline_severe_thrombocytopenia": d["plt"] < 80.0,
    }
    bad = np.zeros(n, bool)
    counts = {}
    for k, mask in reasons.items():
        counts[k] = int(mask.sum())
        bad |= mask
    return ~bad, counts


def _follow_up(n, rng, dropout=0.35, min_years=0.10):
    t = np.ones(n)
    drop = rng.random(n) < dropout
    t[drop] = np.clip(rng.random(drop.sum()), min_years, 1.0)
    return t


def calibrate_baseline_rate(p, n=300_000, seed=20261228):
    """Small, approximate test fixture. The main pipeline uses calibration.run_sustain_mcmc."""
    target = np.array([p["ev.q1"], p["ev.median"], p["ev.q3"]])

    def unpack(theta):
        lam_ref, shape = np.exp(theta[:2])
        drop = 0.05 + 0.40 / (1.0 + np.exp(-theta[2]))
        return lam_ref, shape, drop

    def achieved(theta, seed_):
        lam_ref, shape, drop = unpack(theta)
        rng = np.random.default_rng(seed_)
        u = rng.gamma(shape, 1.0 / shape, size=n)
        lam = lam_ref * u
        counts = rng.poisson(lam)
        eligible = (counts >= 2) & (counts <= 10)
        lam = lam[eligible]
        t = _follow_up(lam.size, rng, drop)
        rate = rng.poisson(lam * t) / t
        return np.percentile(rate, [25, 50, 75]), float(eligible.mean())

    wts = np.array([1.0, 2.0, 1.0])

    def obj(theta):
        got, _ = achieved(theta, seed)
        return float(np.sum((wts * np.log((got + 0.05) / (target + 0.05))) ** 2))

    best, best_obj = None, np.inf
    for x0 in ([np.log(3.0), np.log(0.8), 0.5],
               [np.log(3.5), np.log(0.65), 1.0],
               [np.log(2.5), np.log(1.2), -0.5]):
        s = optimize.minimize(obj, x0, method="Nelder-Mead",
                              options={"xatol": 1e-4, "fatol": 1e-9, "maxiter": 500})
        if s.fun < best_obj:
            best, best_obj = s, s.fun
    lam_ref, shape, drop = unpack(best.x)
    got, frac = achieved(best.x, seed + 7)
    return float(lam_ref), float(shape), got, float(frac), float(drop)


def build_population(n, p, lam_ref, shape, rng, min_prior_voc=2,
                     marginal_overrides=None, record_exclusions=False, hbss_only=False):
    """Draw n clinically plausible, eligible virtual adults with correlated PK random effects."""
    all_keys = ORDER + ["sex", "genotype"]
    cols = {k: [] for k in all_keys}
    prior = []
    kept = 0
    total_screened = 0
    excl_totals = {}
    ineligible_voc = 0
    physiologically_ineligible = 0

    while kept < n:
        batch = max(int((n - kept) * 3.0), 3000)
        total_screened += batch
        d = draw_covariates(batch, rng, shape, marginal_overrides=marginal_overrides, hbss_only=hbss_only)
        phys_ok, ex_c = physiological_filter(d)
        physiologically_ineligible += int((~phys_ok).sum())
        for k, v in ex_c.items():
            excl_totals[k] = excl_totals.get(k, 0) + v
        counts = rng.poisson(lam_ref * d["frailty"])
        voc_ok = counts >= min_prior_voc if min_prior_voc > 0 else np.ones(batch, bool)
        ineligible_voc += int((phys_ok & ~voc_ok).sum())
        keep = phys_ok & voc_ok
        take = min(int(keep.sum()), n - kept)
        sel = np.flatnonzero(keep)[:take]
        for k in all_keys:
            cols[k].append(d[k][sel])
        prior.append(counts[sel])
        kept += take

    pop = {k: np.concatenate(v)[:n] for k, v in cols.items()}
    pop["prior_voc"] = np.concatenate(prior)[:n]
    pop["lam_ref"] = np.full(n, float(lam_ref))

    # Correlated imatinib PK random effects (Widmer 2006: IIV_CL=36%, IIV_V=63%, r=0.80)
    r_im = p["im.corr_clv"]
    z_im = rng.multivariate_normal([0.0, 0.0], [[1.0, r_im], [r_im, 1.0]], size=n, method="cholesky")
    s_cl = np.sqrt(np.log(1.0 + p["im.iiv_cl"] ** 2))
    s_v = np.sqrt(np.log(1.0 + p["im.iiv_v"] ** 2))
    pop["im_cl"] = p["im.cl"] * np.exp(s_cl * z_im[:, 0])
    pop["im_v"] = p["im.v"] * np.exp(s_v * z_im[:, 1])

    # Correlated HU PK random effects (CPT 2026 / Paule 2011: IIV_CL=27.4%, IIV_V=42.3%, r=0.71)
    r_hu = p["hu.corr_clv"]
    z_hu = rng.multivariate_normal([0.0, 0.0], [[1.0, r_hu], [r_hu, 1.0]], size=n, method="cholesky")
    sh_cl = np.sqrt(np.log(1.0 + p["hu.iiv_cl"] ** 2))
    sh_v = np.sqrt(np.log(1.0 + p["hu.iiv_v1"] ** 2))
    pop["hu_cl_eta"] = np.exp(sh_cl * z_hu[:, 0])
    pop["hu_v1_eta"] = np.exp(sh_v * z_hu[:, 1])
    pop["adherence_target"] = np.full(n, p["des.adherence"])

    if record_exclusions:
        excl_totals["ineligible_prior_voc"] = ineligible_voc
        excl_totals["physiologically_ineligible_unique"] = physiologically_ineligible
        excl_totals["eligible_not_sampled"] = total_screened - physiologically_ineligible - ineligible_voc - n
        excl_totals["total_screened"] = total_screened
        excl_totals["retained"] = n
        return pop, excl_totals
    return pop
