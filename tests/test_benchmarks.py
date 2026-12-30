"""Regression checks for scientific scope and units of the cohort comparisons."""
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src import acceptance as AC, benchmarks as BM, params as PM, simulate as SIM, vpop as VP


def test_paule_table3_cohort_medians():
    p = PM.default_params()
    df, fraction = BM.paule_longitudinal_benchmark(p)
    assert list(zip(df.biomarker, df.month, df.observed_ref, df.observed_n)) == [
        ("HbF (%)", 0, 6.3, 65), ("MCV (fL)", 0, 90, 74),
        ("HbF (%)", 6, 15.7, 46), ("MCV (fL)", 6, 111, 55),
    ]
    assert df.loc[df.month == 0, "within_pi90"].isna().all()
    after = df.loc[df.month == 6]
    covered = after.observed_ref.between(after.pi90_lo, after.pi90_hi)
    assert fraction == covered.mean()
    assert (after.within_pi90 == covered).all()
    assert df.pred_median.between(df.pi90_lo, df.pi90_hi).all()
    assert df.interval_target.eq("cohort median").all()
    # A 74-person median of baseline MCV should be much tighter than
    # the interval for individual MCV measurements (SD about 9 fL).
    baseline_mcv = df.loc[(df.month == 0) & (df.biomarker == "MCV (fL)")].iloc[0]
    assert 3 < baseline_mcv.pi90_hi - baseline_mcv.pi90_lo < 6


def test_lifespan_weights_birth_flows():
    p = PM.default_params()
    pop = VP.build_population(64, p, 2.6, 0.8, np.random.default_rng(2))
    b = SIM.baseline(pop, p, p["des.hu_mgkg"])
    loss_low = b["k_low_i"] + p["ery.kD"] * b["init"]["D_low"]
    loss_high = b["k_high_i"] + p["ery.kD"] * b["init"]["D_high"]
    birth_high = b["init"]["F"]
    life = AC.baseline_rbc_lifespan(b)
    np.testing.assert_allclose(life, (1.0 - birth_high) / loss_low + birth_high / loss_high)
    # Circulating stocks overrepresent the longer-lived component.
    assert life.mean() < np.mean((1 - b["phi_high0"]) / loss_low + b["phi_high0"] / loss_high)


def test_longitudinal_gate_unavailable_even_with_coverage(monkeypatch):
    p = PM.default_params()
    pop = VP.build_population(32, p, 2.6, 0.8, np.random.default_rng(2))
    streams = SIM.make_streams(32, 364, np.random.default_rng(5))
    df, _ = BM.paule_longitudinal_benchmark(p, n_sim=30)
    df.loc[df.month == 6, "within_pi90"] = True
    monkeypatch.setattr(BM, "paule_longitudinal_benchmark", lambda p: (df, 1.0))
    full_msh = BM.msh_holdout_benchmark
    monkeypatch.setattr(BM, "msh_holdout_benchmark", lambda *args: full_msh(*args, n_sim=64))
    rows, msh, _ = AC.run_all(pop, p, streams, 2.6, 0.8)
    gate, = (row for row in rows if "longitudinal" in row["test"])
    assert gate["status"] == "NOT EVALUABLE"
    assert not gate["passed"]
    assert all(row["passed"] == (row["status"] == "PASS") for row in rows)
    assert not msh["protocol_titration"]


def test_iranian_comparison_pairs_cohorts_and_rebuilds_effects(monkeypatch):
    membrane = []

    def inspect_arm(pop, p, b, tab, streams, weeks):
        np.testing.assert_allclose(b["hu_dose"], 1000.0)
        membrane.append(float(tab["ebar"].max()))
        # Deterministic subject-specific output reveals any resampling mismatch.
        return {"admissions": np.arange(pop["wt"].size) % 13}

    monkeypatch.setattr(SIM, "simulate_arm", inspect_arm)
    df = BM.iranian_pilot_benchmark(PM.default_params(), 2.6, 0.8, n_rep=20)
    assert membrane[:2] == [0.0, 0.0]
    assert min(membrane[2:]) > 0
    assert df.sim_pre_median.nunique() == df.sim_decline_median_pct.nunique() == 1
    assert df.observed_decline_pct.iloc[0] == pytest.approx(100.0 * (1.0 - 16 / 62))
