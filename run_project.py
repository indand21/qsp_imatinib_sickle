"""
Revised exploratory imatinib + hydroxyurea sickle cell QSP analysis.

Implements the following stages of the research proposal:
  1. 4-chain Bayesian MCMC calibration (SUSTAIN) + ArviZ R-hat/ESS + identifiability
  2. Virtual population (default 2,000 adults) with physiological exclusion log
  3. Numerical checks, PK comparisons, descriptive Paule medians, Quinn RBC
     lifespan and an approximation to the MSH trial without protocol titration
  4. External benchmarks (Odisha Cuttack 10 mg/kg/d exploratory, Iranian pilot, IMPACT-SCA)
  5. Paired 52-week full-scale trial simulation (2,000 adults x 200 parameter draws,
     parallelized across CPU cores) with auto-doubling check for MCSE < 0.02 & < 0.50 pp
     plus independent seed replication
  6. Comprehensive stress tests across exposure, mechanism, marrow, and adherence/design
  7. Morris screening + Shapley decomposition of predictive skill + exploratory VOI
  8. Partially pooled subgroup analysis (HbF, eGFR, prior VOCs, ANC, HbSS vs HbSbeta0)
  9. Negative binomial clinical trial sample-size & power simulation (5,000 reps/design)

Usage:
    python run_project.py                       # Full proposal size: 2000 x 200
    python run_project.py --patients 500 --draws 50   # Fast check
"""
import argparse, json, os, platform, sys, time, pathlib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src import (
    params as PM, vpop as VP, simulate as SIM, scenarios as SC,
    priors as PR, acceptance as AC, calibration as CAL, benchmarks as BM,
    sensitivity as SENS, trial_power as TP, derive, endpoints,
)


def arm_metrics(res, ref=None):
    py = float(res["person_years"].sum())
    rate = float(res["events"].sum()) / max(py, 1e-9)
    adm = float(res["admissions"].sum()) / max(py, 1e-9)
    acs = float(res["acs_events"].sum()) / max(py, 1e-9)
    opioid_rate = float(res["opioid_enc"].sum()) / max(py, 1e-9)
    home_pain = float(res["home_pain_days"].sum()) / max(py, 1e-9)
    on_tx_py = float(res["on_tx_py"].sum())
    on_tx_rate = float(res["on_tx_events"].sum()) / max(on_tx_py, 1e-9)

    voc_risk, ttf_day = endpoints.first_event(res, "first_voc_day")
    ttf_mo = ttf_day / 30.4375

    pre_existing = res["_pre_existing"]
    incident = ~pre_existing
    sig_inc = res["signal"][incident]
    lat_inc = res["latent_signal"][incident]
    lat_freq = endpoints.first_event(res, "latent_day", incident)[0]
    det_prob = float((res["signal"][incident] & lat_inc).sum() / max(lat_inc.sum(), 1))

    rec_d = res["recovery_days"]
    rec_valid = rec_d[rec_d >= 0.0]
    med_rec_days = float(np.median(rec_valid)) if rec_valid.size > 0 else np.nan
    def end_mean(key):
        values = res[key][res["completed"]]
        return float(values.mean()) if values.size else np.nan

    m = dict(
        rate=rate, on_tx_rate=on_tx_rate, admission_rate=adm, acs_rate=acs,
        opioid_rate=opioid_rate, home_pain_days_py=home_pain,
        ttf_voc_months=ttf_mo, zero_voc=1.0 - voc_risk,
        completed_n=int(res["completed"].sum()), safety_n=int(incident.sum()),
        deaths_pct=100.0 * float(res["deaths"].mean()),
        signal_risk=100.0 * endpoints.signal_risk(res, incident),
        crude_signal_pct=100.0 * float(sig_inc.mean()),
        latent_signal_risk=100.0 * lat_freq,
        signal_detection_prob=det_prob,
        sig_anc=100.0 * float(res["sig_anc"][incident].mean()),
        sig_plt=100.0 * float(res["sig_plt"][incident].mean()),
        sig_retic=100.0 * float(res["sig_retic"][incident].mean()),
        sig_hb=100.0 * float(res["sig_hb"][incident].mean()),
        sig_anc_severe=100.0 * float(res["sig_anc_severe"][incident].mean()),
        sig_hb_drop2=100.0 * float(res["sig_hb_drop"][incident].mean()),
        sig_simultaneous=100.0 * float(res["sig_simult"][incident].mean()),
        nadir_anc_median=float(np.median(res["nadir_anc"])),
        nadir_plt_median=float(np.median(res["nadir_plt"])),
        nadir_hb_median=float(np.median(res["nadir_hb"])),
        nadir_retic_median=float(np.median(res["nadir_retic"])),
        recovery_days_median=med_rec_days,
        days_below_any_mean=float(res["days_below_any"].mean()),
        days_off_hu=float(res["days_off_hu"].mean()),
        days_off_im=float(res["days_off_im"].mean()),
        pct_hu_exposure_lost=float(res["hu_exposure_lost_pct"].mean()),
        pct_hu_policy_lost=float(res["hu_policy_lost_pct"].mean()),
        hb=end_mean("hb"), hbf=end_mean("hbf"), mcv=end_mean("mcv"),
        anc=end_mean("anc"), plt=end_mean("plt"), retic=end_mean("retic"),
        injury=end_mean("d_bar"), deform_obs=end_mean("deform_obs"), mp_obs=end_mean("mp_obs"),
        unbound_full_umol=float(res["u_full"].mean()),
        red_cell_full_umol=float(res["c_rbc_full"].mean()),
        membrane_effect=float(res["ebar"].mean()),
        pain_effect=float(res["epain"].mean()),
        unbound_umol=float(res["u_mean"].mean()),
        red_cell_umol=float(res["c_rbc"].mean()),
        person_years=py,
    )
    if ref is not None:
        m["rate_ratio"] = rate / ref["rate"] if ref["rate"] > 0 else np.nan
        m["on_tx_rate_ratio"] = on_tx_rate / ref["on_tx_rate"] if ref["on_tx_rate"] > 0 else np.nan
        m["events_avoided_per_100py"] = 100.0 * (ref["rate"] - rate)
        m["excess_signal_pp"] = m["signal_risk"] - ref["signal_risk"]
        m["excess_latent_pp"] = m["latent_signal_risk"] - ref["latent_signal_risk"]
    else:
        m["rate_ratio"] = 1.0
        m["on_tx_rate_ratio"] = 1.0
        m["events_avoided_per_100py"] = 0.0
        m["excess_signal_pp"] = 0.0
        m["excess_latent_pp"] = 0.0
    m["excess_crude_pp"] = m["crude_signal_pct"] - (ref or m)["crude_signal_pct"]
    if "vascular_episodes" in res:
        m["vascular_rate"] = float(res["vascular_episodes"].sum()) / max(py, 1e-9)
        m["home_episode_rate"] = float(res["home_episodes"].sum()) / max(py, 1e-9)
        m["attended_episode_share"] = float(res["events"].sum()) / max(res["vascular_episodes"].sum(), 1)
    return m


def one_draw(pop, base_p, draw_idx, seed, weeks, stress=None, scen_subset=None,
             arms_dict=None, include_mortality=True, posterior=None, audit_path=None,
             *, inner_replica=0, scenario_parameters=None, record_counts=False):
    """Run all requested scenarios x arms for one parameter draw on shared streams."""
    rng = np.random.default_rng(seed)
    theta = PR.draw(rng)
    cl_scale = theta.pop("__im_cl_scale")
    p_draw = dict(base_p)
    p_draw.update(theta)
    if posterior is not None:
        # Sample a joint row, preserving the correlation between calibration
        # parameters. Cohort and random streams are shared across all arms.
        r_cal = np.random.default_rng([seed, 818])
        lam, shape, dropout = posterior[r_cal.integers(len(posterior))]
        if inner_replica:
            r_cal = np.random.default_rng([seed, 818, inner_replica])
        p_draw["des.dropout"] = float(dropout)
        pop = VP.build_population(len(pop["wt"]), p_draw, lam, shape, r_cal)
    else:
        shape = np.nan
    if stress:
        p_draw, extra_scale = SC.apply_overrides(p_draw, stress)
        cl_scale *= extra_scale

    n, days = pop["wt"].size, int(weeks * 7)
    extended = p_draw.get("dynamic_imatinib", False) or p_draw.get("voc_model") == "marked"
    stream_seed = [seed + 100_000, inner_replica] if inner_replica else seed + 100_000
    streams = SIM.make_streams(n, days, np.random.default_rng(stream_seed), extended=extended)

    pre_existing = ((pop["anc"] < base_p["sig.anc"]) | (pop["plt"] < base_p["sig.plt"])
                    | (pop["hb"] < base_p["sig.hb"])
                    | ((pop["retic"] < base_p["sig.retic"]) & (pop["hb"] < base_p["sig.hb_for_retic"])))

    arms = arms_dict or SC.ARMS
    if next(iter(arms)) != "control":
        raise ValueError("Paired analysis requires control first")
    rc = {k: SIM.red_cell_exposure(pop, p_draw, v["dose_mg"], v["tau_h"], cl_scale)
          for k, v in arms.items()}

    rows = []
    audit = []
    names = scen_subset or list(SC.SCENARIOS)
    # Cache control arm by (beta_S, beta_D) to avoid redundant identical control runs
    ctrl_cache = {}
    for sname in names:
        p, _ = SC.apply_overrides(p_draw, SC.SCENARIOS[sname]["overrides"])
        if scenario_parameters:
            if set(scenario_parameters) - {"ev.pain_effect"}:
                raise ValueError("Only the care-seeking coefficient can override a mechanism")
            p.update(scenario_parameters)
        b = SIM.baseline(pop, p, p["des.hu_mgkg"])
        s0, _ = SIM.susceptibility(b, b["init"]["R_low"], b["init"]["R_high"])
        hb0 = b["init"]["R_low"] + b["init"]["R_high"]
        d0 = (b["init"]["D_low"] * b["init"]["R_low"]
              + b["init"]["D_high"] * b["init"]["R_high"]) / hb0
        bstats = {"s_mean": s0.copy(), "d_mean": d0.copy(),
                  "s_sd": max(float(s0.std()), 0.05), "d_sd": max(float(d0.std()), 0.02)}

        ref = None
        ctrl_key = (round(p["ev.beta_S"], 8), round(p["ev.beta_D"], 8), p.get("hbf_dist"), p.get("policy"))
        for aname, acfg in arms.items():
            if aname == "control" and ctrl_key in ctrl_cache and not audit_path:
                m = dict(ctrl_cache[ctrl_key])
            else:
                tab = SIM.effect_table(rc[aname], p, n)
                res = SIM.simulate_arm(pop, p, b, tab, streams, weeks=weeks,
                                       baseline_stats=bstats, include_mortality=include_mortality)
                res["_pre_existing"] = pre_existing
                if audit_path and sname == "combined" and aname in ("control", "primary_addon"):
                    audit.append(pd.DataFrame(dict(
                        arm=aname, person=np.arange(n), eligible=(~pre_existing).astype(int),
                        obs_days=res["obs_days"], deaths=res["deaths"].astype(int),
                        signal_day=res["signal_day"], first_voc_day=res["first_voc_day"],
                        **({"events": res["events"], "vascular": res["vascular_episodes"],
                            "acs": res["acs_events"]} if record_counts else {}))))
                m = arm_metrics(res, ref)
                if record_counts:
                    m.update(event_count=int(res["events"].sum()), acs_count=int(res["acs_events"].sum()),
                             latent_count=int(res["vascular_episodes"].sum()),
                             home_count=int(res["home_episodes"].sum()),
                             care_coefficient=p["ev.pain_effect"])
                if aname == "control":
                    ctrl_cache[ctrl_key] = dict(m)
            if aname == "control":
                ref = m
            rows.append(dict(
                scenario=sname, scenario_label=SC.SCENARIOS[sname]["label"],
                arm=aname, arm_label=acfg["label"], draw=draw_idx,
                beta_S=p["ev.beta_S"], beta_D=p["ev.beta_D"],
                emax=p["mem.emax"], ec50=p["mem.ec50"], K=p["rbc.K"],
                fu=p["im.fu"], hu_cl=p["hu.cl"],
                anc_supp_im=p["anc.supp_im"], plt_supp_im=p["plt.supp_im"],
                ery_supp_im=p["ery.supp_im"], omega=p["marrow.omega"],
                im_cl_scale=cl_scale, lam_ref=pop["lam_ref"][0], frailty_shape=shape,
                dropout=p["des.dropout"], simulation_seed=seed, **m,
            ))
    if audit:
        pd.concat(audit).to_csv(audit_path, index=False)
    return rows


def summarise(df, p):
    keys = [
        "rate", "on_tx_rate", "rate_ratio", "on_tx_rate_ratio",
        "events_avoided_per_100py", "admission_rate", "acs_rate",
        "opioid_rate", "home_pain_days_py", "ttf_voc_months", "zero_voc", "deaths_pct",
        "signal_risk", "latent_signal_risk", "signal_detection_prob", "crude_signal_pct",
        "excess_crude_pp", "completed_n", "safety_n", "pct_hu_policy_lost",
        "unbound_full_umol", "red_cell_full_umol",
        "excess_signal_pp", "excess_latent_pp",
        "sig_anc", "sig_plt", "sig_retic", "sig_hb",
        "sig_anc_severe", "sig_hb_drop2", "sig_simultaneous",
        "nadir_anc_median", "nadir_plt_median", "nadir_hb_median", "recovery_days_median",
        "days_below_any_mean", "pct_hu_exposure_lost", "days_off_im",
        "hb", "hbf", "mcv", "anc", "plt", "injury", "membrane_effect",
        "unbound_umol", "red_cell_umol",
    ]
    out = []
    for (s, a), g in df.groupby(["scenario", "arm"], sort=False):
        row = dict(scenario=s, scenario_label=g["scenario_label"].iloc[0],
                   arm=a, arm_label=g["arm_label"].iloc[0], draws=len(g))
        for k in keys:
            vals = g[k].dropna()
            if k == "ttf_voc_months":
                # Not reached is beyond the observed horizon. Do not silently
                # condition the median on just the draws that crossed 50%.
                vals = g[k]
            for suffix, value in zip(("lo", "median", "hi"), np.percentile(vals, [2.5, 50, 97.5])
                                     if len(vals) else [np.nan]*3):
                row[f"{k}_{suffix}"] = float(value)
        meets_rr = g["rate_ratio"] <= p["des.target_rr"]
        meets_pp = g["excess_signal_pp"] <= p["des.target_pp"]
        row["p_meets_benefit"] = float(meets_rr.mean())
        row["p_meets_risk"] = float(meets_pp.mean())
        row["p_meets_both"] = float((meets_rr & meets_pp).mean())
        out.append(row)
    return pd.DataFrame(out)


def threshold_grid(df, rr_thresholds, pp_thresholds):
    rows = []
    for (s, a), g in df.groupby(["scenario", "arm"], sort=False):
        if a == "control":
            continue
        for rr in rr_thresholds:
            for pp in pp_thresholds:
                rows.append(dict(
                    scenario=s, arm=a, rr_threshold=rr, pp_ceiling=pp,
                    p_meets_both=float(((g["rate_ratio"] <= rr)
                                        & (g["excess_signal_pp"] <= pp)).mean()),
                ))
    return pd.DataFrame(rows)


def compute_mc_precision(df):
    """Monte Carlo errors of draw means. Median and joint errors are separate."""
    mc = []
    for (s, a), g in df.groupby(["scenario", "arm"], sort=False):
        if a == "control":
            continue
        mc.append(dict(
            scenario=s, arm=a, draws=len(g),
            rr_mcse=float(g["rate_ratio"].std(ddof=1) / np.sqrt(len(g))),
            excess_pp_mcse=float(g["excess_signal_pp"].std(ddof=1) / np.sqrt(len(g))),
            rr_target=0.02, pp_target=0.50,
        ))
    mc = pd.DataFrame(mc)
    mc["rr_meets"] = mc["rr_mcse"] < 0.02
    mc["pp_meets"] = mc["excess_pp_mcse"] < 0.50
    return mc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", type=int, default=2000)
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--stress-draws", type=int, default=40)
    ap.add_argument("--subgroup-draws", type=int, default=40)
    ap.add_argument("--morris-traj", type=int, default=16)
    ap.add_argument("--power-reps", type=int, default=5000)
    ap.add_argument("--weeks", type=int, default=52)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--jobs", type=int, default=max(1, min(10, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--resume", action="store_true",
                    help="Reuse completed Stages 1-6 outputs on disk and finish Stages 7-9")
    ap.add_argument("--out", default="revised")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    if args.weeks != 52:
        ap.error("The decision endpoints and acceptance suite require 52 weeks.")
    if args.draws < 2:
        ap.error("Need at least two draws for Monte Carlo precision.")
    if args.resume:
        metadata_path = out / "run_metadata.json"
        if not metadata_path.exists() or not (out / "incidence_audit.csv").is_file():
            ap.error("Cannot resume without revised run metadata and first-event records.")
        saved = json.loads(metadata_path.read_text())
        expected = dict(analysis_version=2, seed=args.seed, patients=args.patients,
                        requested_draws=args.draws, weeks=args.weeks, stress_draws=args.stress_draws)
        if any(saved.get(k) != v for k, v in expected.items()):
            ap.error("Saved analysis settings differ. Use the matching settings or a fresh output folder.")
    t_start = time.time()

    p = PM.default_params()
    print(f"Starting full QSP pipeline: {args.patients} adults x {args.draws} draws on {args.jobs} cores (resume={args.resume})")

    # 1. Bayesian 4-chain MCMC calibration (SUSTAIN HU subgroup)
    print("[1/9] Running 4-chain Bayesian MCMC calibration (SUSTAIN)...")
    mcmc = CAL.run_sustain_mcmc(p, n_chains=4, n_tune=1400, n_draws=2800, n_crn=12_000, seed=args.seed + 1)
    med = mcmc["posterior_medians"]
    posterior = mcmc["posterior_draws"][["lam_ref", "frailty_shape", "dropout"]].to_numpy()
    lam_ref, shape, drop = med["lam_ref"], med["frailty_shape"], med["dropout"]
    p["des.dropout"] = drop
    if args.resume:
        original = pd.read_csv(out / "mcmc_posterior_draws.csv", float_precision="round_trip")
        if not np.allclose(original.values, posterior, rtol=1e-12, atol=1e-12):
            ap.error("Calibration has changed. Use a fresh output folder.")
    mcmc["summary"].to_csv(out / "mcmc_diagnostics.csv", index=False)
    mcmc["identifiability"].to_csv(out / "identifiability_diagnostics.csv", index=False)
    mcmc["posterior_draws"].to_csv(out / "mcmc_posterior_draws.csv", index=False)
    calib = dict(
        lam_ref=float(lam_ref), frailty_shape=float(shape), dropout=float(drop),
        eligible_fraction=float(mcmc["eligible_fraction"]),
        achieved_q1=float(mcmc["achieved_quantiles"][0]),
        achieved_median=float(mcmc["achieved_quantiles"][1]),
        achieved_q3=float(mcmc["achieved_quantiles"][2]),
        target_q1=p["ev.q1"], target_median=p["ev.median"], target_q3=p["ev.q3"],
        rhat_ok=mcmc["rhat_ok"], ess_ok=mcmc["ess_ok"],
        prior_predictive=mcmc["prior_predictive"],
        posterior_predictive=mcmc["posterior_predictive"],
    )
    print(f"      MCMC done ({time.time()-t_start:.1f}s) | R-hat<1.01={mcmc['rhat_ok']}, ESS>400={mcmc['ess_ok']}")

    if args.resume and (out / "draw_level_results.csv").exists() and (out / "stress_tests.csv").exists():
        print("[2-6/9] Resuming from completed Stages 2-6 artifacts on disk...")
        exclusions = json.loads((out / "population_exclusions.json").read_text())
        vdf = pd.read_csv(out / "virtual_population.csv", float_precision="round_trip")
        pop = {c: vdf[c].values for c in vdf.columns}
        pop["lam_ref"] = np.full(len(vdf), float(lam_ref))
        pop["adherence_target"] = np.full(len(vdf), p["des.adherence"])
        acc = pd.read_csv(out / "acceptance_tests.csv")
        msh = BM.msh_holdout_benchmark(p, lam_ref, shape)
        odisha = json.loads((out / "odisha_exploratory_benchmark.json").read_text())
        impact = json.loads((out / "impact_sca_benchmark.json").read_text())
        df = pd.read_csv(out / "draw_level_results.csv", float_precision="round_trip")
        summary = pd.read_csv(out / "scenario_summary.csv")
        mc = pd.read_csv(out / "monte_carlo_precision.csv")
        st = pd.read_csv(out / "stress_tests.csv")
        total_draws = int(df["draw"].nunique())
        if total_draws != saved["draws"] or len(vdf) != args.patients or len(df) != 20*total_draws:
            ap.error("Saved main analysis is incomplete.")
        print(f"      Loaded {len(vdf)} adults, {total_draws} main draws, {len(st)} stress entries")
    else:
        # 2. Virtual adult population with physiological exclusion logging
        print(f"[2/9] Building virtual cohort (n={args.patients})...")
        pop, exclusions = VP.build_population(
            args.patients, p, lam_ref, shape, np.random.default_rng(args.seed),
            min_prior_voc=2, record_exclusions=True,
        )
        (out / "population_exclusions.json").write_text(json.dumps(exclusions, indent=2))
        pd.DataFrame({k: pop[k] for k in [
            "age", "sex", "genotype", "wt", "egfr", "hbf", "hb", "mcv",
            "retic", "anc", "plt", "agp", "frailty", "prior_voc", "im_cl", "im_v", "hu_cl_eta",
        ]}).to_csv(out / "virtual_population.csv", index=False)

        # 3. Retain failed and non-evaluable tests for research interpretation.
        print("[3/9] Running acceptance test suite & external benchmarks...")
        acc_streams = SIM.make_streams(args.patients, args.weeks * 7, np.random.default_rng(args.seed + 10))
        acc_rows, msh, paule_df = AC.run_all(pop, p, acc_streams, lam_ref, shape)
        acc = pd.DataFrame(acc_rows)
        acc.to_csv(out / "acceptance_tests.csv", index=False)
        paule_df.to_csv(out / "paule_longitudinal_benchmark.csv", index=False)
        print(f"      Acceptance: {int(acc['passed'].sum())}/{len(acc)} passed ({time.time()-t_start:.1f}s)")

        # 4. Remaining external benchmarks (Odisha exploratory, Iranian pilot, IMPACT-SCA)
        odisha = BM.odisha_fixed_dose_benchmark(p, lam_ref, shape, seed=args.seed + 20)
        iran_df = BM.iranian_pilot_benchmark(p, lam_ref, shape, n_rep=500, seed=args.seed + 30)
        impact = BM.impact_sca_benchmark(p, pop, seed=args.seed + 40)
        (out / "odisha_exploratory_benchmark.json").write_text(json.dumps(odisha, indent=2))
        iran_df.to_csv(out / "iranian_pilot_benchmark.csv", index=False)
        (out / "impact_sca_benchmark.json").write_text(json.dumps(impact, indent=2))
        print(f"      External benchmarks saved ({time.time()-t_start:.1f}s)")

        # 5. Full paired simulation (2,000 adults x 200 draws; auto-extend if MCSE > target)
        print(f"[4/9] Running paired trial simulation ({args.patients} x {args.draws} draws)...")
        nested = Parallel(n_jobs=args.jobs, prefer="processes")(
            delayed(one_draw)(pop, p, d, args.seed + 1000 + d, args.weeks,
                              posterior=posterior,
                              audit_path=out / "incidence_audit.csv" if d == 0 else None)
            for d in range(args.draws)
        )
        rows = [r for sub in nested for r in sub]
        df = pd.DataFrame(rows)
        mc = compute_mc_precision(df)

        total_draws = args.draws
        if not (mc["rr_meets"].all() and mc["pp_meets"].all()):
            extra = args.draws
            print(f"      MCSE above target (worst RR={mc['rr_mcse'].max():.4f}, "
                  f"PP={mc['excess_pp_mcse'].max():.3f}); doubling with +{extra} draws...")
            nested2 = Parallel(n_jobs=args.jobs, prefer="processes")(
                delayed(one_draw)(pop, p, total_draws + d, args.seed + 1000 + total_draws + d,
                                  args.weeks, posterior=posterior)
                for d in range(extra)
            )
            rows += [r for sub in nested2 for r in sub]
            total_draws += extra
            df = pd.DataFrame(rows)
            mc = compute_mc_precision(df)

        df.to_csv(out / "draw_level_results.csv", index=False)
        summary = summarise(df, p)
        summary.to_csv(out / "scenario_summary.csv", index=False)
        mc.to_csv(out / "monte_carlo_precision.csv", index=False)
        threshold_grid(df, [0.85, 0.80, 0.75, 0.70, 0.65], [2.0, 5.0, 8.0, 10.0]) \
            .to_csv(out / "threshold_sensitivity.csv", index=False)
        print(f"      Main run done ({total_draws} draws, {time.time()-t_start:.1f}s) | "
              f"RR MCSE max={mc['rr_mcse'].max():.4f}, PP MCSE max={mc['excess_pp_mcse'].max():.3f}")

    # Independent seed replication check (proposal p. 11)
    print("[5/9] Running independent-seed replication check...")
    rep_draws = min(100, args.draws)
    rep_nested = Parallel(n_jobs=args.jobs, prefer="processes")(
        delayed(one_draw)(pop, p, d, args.seed + 900_000 + d, args.weeks,
                          scen_subset=["combined"], posterior=posterior,
                          arms_dict={k: SC.ARMS[k] for k in ("control", "primary_addon")})
        for d in range(rep_draws)
    )
    rep_df = pd.DataFrame([r for sub in rep_nested for r in sub])
    rep_df.to_csv(out / "seed_replication.csv", index=False)
    rep_comb = rep_df[(rep_df["scenario"] == "combined") & (rep_df["arm"] == "primary_addon")]
    main_comb = df[(df["scenario"] == "combined") & (df["arm"] == "primary_addon")]
    seed_rep = dict(
        replicate_draws=rep_draws,
        main_combined_rr_median=float(main_comb["rate_ratio"].median()),
        rep_combined_rr_median=float(rep_comb["rate_ratio"].median()),
        main_combined_pp_median=float(main_comb["excess_signal_pp"].median()),
        rep_combined_pp_median=float(rep_comb["excess_signal_pp"].median()),
        main_p_both=float(((main_comb["rate_ratio"] <= 0.75) & (main_comb["excess_signal_pp"] <= 5.0)).mean()),
        rep_p_both=float(((rep_comb["rate_ratio"] <= 0.75) & (rep_comb["excess_signal_pp"] <= 5.0)).mean()),
    )

    if not (args.resume and (out / "stress_tests.csv").exists()):
        # 6. Prespecified stress tests across all 4 domains
        print(f"[6/9] Running all prespecified stress tests ({args.stress_draws} draws each)...")
        stress_tasks = []
        for domain, items in SC.STRESS.items():
            for label, ov in items.items():
                for d in range(args.stress_draws):
                    stress_tasks.append((domain, label, ov, d))

        def _run_stress_task(domain, label, ov, d):
            res_rows = one_draw(pop, p, d, args.seed + 20_000 + d, args.weeks,
                                stress=ov, scen_subset=["vascular", "combined"], posterior=posterior,
                                arms_dict={"control": SC.ARMS["control"],
                                           "primary_addon": SC.ARMS["primary_addon"]})
            return [dict(domain=domain, stress=label, **r) for r in res_rows]

        s_nested = Parallel(n_jobs=args.jobs, prefer="processes")(
            delayed(_run_stress_task)(dom, lab, ov, d) for dom, lab, ov, d in stress_tasks
        )
        sdf = pd.DataFrame([r for sub in s_nested for r in sub])
        sdf.to_csv(out / "stress_draw_level.csv", index=False)

        st_rows = []
        for (dom, lab, sc), g in sdf[sdf["arm"] == "primary_addon"].groupby(["domain", "stress", "scenario"], sort=False):
            st_rows.append(dict(
                domain=dom, stress=lab, scenario=sc, draws=len(g),
                rate_ratio_median=float(np.median(g["rate_ratio"])),
                rate_ratio_lo=float(np.percentile(g["rate_ratio"], 2.5)),
                rate_ratio_hi=float(np.percentile(g["rate_ratio"], 97.5)),
                on_tx_rr_median=float(np.median(g["on_tx_rate_ratio"])),
                excess_pp_median=float(np.median(g["excess_signal_pp"])),
                excess_pp_lo=float(np.percentile(g["excess_signal_pp"], 2.5)),
                excess_pp_hi=float(np.percentile(g["excess_signal_pp"], 97.5)),
                membrane_effect_median=float(np.median(g["membrane_effect"])),
                pct_hu_lost_median=float(np.median(g["pct_hu_exposure_lost"])),
                p_meets_both=float(((g["rate_ratio"] <= p["des.target_rr"])
                                    & (g["excess_signal_pp"] <= p["des.target_pp"])).mean()),
            ))
        st = pd.DataFrame(st_rows)
        st.to_csv(out / "stress_tests.csv", index=False)
        print(f"      Stress tests done ({len(st_rows)} entries, {time.time()-t_start:.1f}s)")

    # 7. Morris screening, predictive Shapley decomposition and exploratory VOI
    print("[7/9] Running Morris screening, conditional Shapley effects & VOI...")
    morris_df = SENS.run_morris_screening(pop, p, weeks=args.weeks,
                                          n_trajectories=args.morris_traj,
                                          seed=args.seed + 30_000, n_jobs=args.jobs)
    morris_df.to_csv(out / "morris_screening.csv", index=False)

    shap_comb = SENS.compute_shapley_effects(df, scenario="combined", arm="primary_addon")
    shap_vasc = SENS.compute_shapley_effects(df, scenario="vascular", arm="primary_addon")
    pd.concat([shap_comb, shap_vasc], ignore_index=True).to_csv(out / "shapley_effects.csv", index=False)

    voi_comb, rev_comb = SENS.compute_voi_and_reversals(df, scenario="combined", arm="primary_addon")
    voi_vasc, rev_vasc = SENS.compute_voi_and_reversals(df, scenario="vascular", arm="primary_addon")
    pd.concat([voi_comb, voi_vasc], ignore_index=True).to_csv(out / "voi_analysis.csv", index=False)
    (out / "decision_reversals.json").write_text(json.dumps(
        {"combined": rev_comb, "vascular": rev_vasc}, indent=2
    ))
    print(f"      Morris/Shapley/VOI done ({time.time()-t_start:.1f}s)")

    # 8. Partially pooled subgroups (continuous modifiers + HbSS vs HbSbeta0)
    print(f"[8/9] Running partially pooled subgroup analysis ({args.subgroup_draws} draws)...")
    sg_df = SENS.partial_pooling_subgroups(pop, p, args.weeks, args.seed + 40_000,
                                           n_draws=args.subgroup_draws, n_jobs=args.jobs)
    sg_df.to_csv(out / "subgroup_summary.csv", index=False)

    # 9. Negative binomial clinical trial sample-size & power simulation (5,000 reps)
    print(f"[9/9] Running NB clinical trial power simulation ({args.power_reps} reps/design)...")
    ctrl_rate_med = float(summary[(summary["scenario"] == "combined") & (summary["arm"] == "control")]["rate_median"].iloc[0])
    # Effective dispersion shape in the eligible >=2 VOC cohort
    elig_rates = pop["lam_ref"] * pop["frailty"]
    eff_shape = float((elig_rates.mean() ** 2) / max(elig_rates.var(), 1e-6))
    pw_df = TP.run_trial_power_grid(ctrl_rate_med, eff_shape, drop,
                                    n_reps=args.power_reps, seed=args.seed + 60_000)
    pw_df.to_csv(out / "trial_power_simulation.csv", index=False)

    # Registers & metadata
    PM.register_table().to_csv(out / "parameter_register.csv", index=False)
    PR.spec_table().to_csv(out / "prior_specification.csv", index=False)

    import scipy, matplotlib, arviz, SALib
    meta = dict(
        calibration=calib,
        exclusions=exclusions,
        msh_check=msh,
        odisha_exploratory=odisha,
        impact_sca=impact,
        seed_replication=seed_rep,
        voi_reversals={"combined": rev_comb, "vascular": rev_vasc},
        trial_power_inputs={"ctrl_rate": ctrl_rate_med, "effective_nb_shape": eff_shape,
                            "dropout": drop, "replicates": args.power_reps},
        patients=args.patients, draws=total_draws, requested_draws=args.draws,
        analysis_version=2, posterior_propagated=True,
        stress_draws=args.stress_draws, subgroup_draws=args.subgroup_draws,
        morris_trajectories=args.morris_traj, weeks=args.weeks, seed=args.seed,
        acceptance_passed=int(acc["passed"].sum()), acceptance_total=len(acc),
        acceptance_by_status=acc.status.value_counts().to_dict(),
        reference_check_followup="complete for numerical and HU direction checks",
        runtime_seconds=round(time.time() - t_start, 1),
        derived_slopes={k: float(v) for k, v in derive.slopes(p).items()},
        provenance_counts=dict(PM.provenance_counts()),
        software_versions={
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
            "arviz": arviz.__version__,
            "SALib": SALib.__version__,
        },
    )
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"ALL PIPELINE STAGES COMPLETE in {meta['runtime_seconds']}s!")
    return df, summary, acc, st, meta


if __name__ == "__main__":
    main()
