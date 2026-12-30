"""Publication-specific state, estimation, matching and Monte Carlo regressions."""
import json
import numpy as np
import pandas as pd
import pytest
from scipy.stats import binomtest

from audit_primary import check_generation
from check_forward_calibration import check_balance, quantiles
from run_publication import POST, SEEDS, read, run_pair
from src import adult_hu, simulate, vpop
from src.publication_model import (FIT, fit_dose_response, mcv_training, model, predict_mcv,
                                   previous, replay, TRAINING)
from src.publication_stats import changes, nested_error, paired, precision, threshold_grid


def small_population(n=60):
    return vpop.build_population(n,model(),3.,.70,np.random.default_rng(271095))


def test_two_exposure_fit_is_reproducible_without_residual_inference():
    fit,profile=fit_dose_response()
    fixed=json.loads(FIT.read_text(encoding="utf-8"))
    assert fit["parameters"]==pytest.approx(fixed["parameters"])
    assert fit["residual_degrees_of_freedom"]==0
    assert np.max(np.abs(fit["residuals_fL"]))<1e-7
    assert profile.low_dose_error_fL.min()<0<profile.low_dose_error_fL.max()
    assert previous()["paule.mcv_gamma"]!=model()["paule.mcv_gamma"]


@pytest.mark.parametrize("i",[0,1])
def test_closed_form_matches_euler_under_both_dose_rules(i):
    p={**model(),"hu_pk_model":"paule"}
    record=mcv_training(p,n=48)[i]
    name,weeks,seed=TRAINING[i]
    pop=adult_hu.make_adult_cohort(name,p,48,seed)
    study=adult_hu.COHORTS[name]
    dose=study["dose"] if study["fixed"] else np.clip(study["dose"]*pop["wt"],500.,2000.)
    day=7*weeks
    snapshot=replay(pop,p,np.tile(dose/pop["wt"],(day,1)),[day])[day]
    calc=predict_mcv(p,record,p["paule.mcv_beta"],p["paule.mcv_gamma"])
    assert np.median(snapshot["mcv"])==pytest.approx(calc,abs=1e-8)


def test_mass_balanced_steady_state_and_exact_replay():
    pop,p=small_population(),model()
    assert all(row["passed"] for row in check_balance(pop,p))
    history=np.full((31,len(pop["wt"])),20.)
    history[4:21,1::2]=0.
    obs=replay(pop,p,history,[1,4,5,21,22,31],baseline_dose=20.)
    for day,rec in obs.items():
        assert rec["observed"].all() and not rec["holds"].any()
        np.testing.assert_allclose(rec["delivered_mgkg"],history[day-1])
        for key in ("anc","plt","hb","mcv","retic"):
            np.testing.assert_allclose(rec[key][::2],pop[key][::2],rtol=1e-10)
    assert np.all(obs[21]["mcv"][1::2]<obs[4]["mcv"][1::2])
    assert np.all(obs[31]["mcv"][1::2]>obs[21]["mcv"][1::2])


def test_release_conversion_isolated_and_lag_does_not_duplicate_hb():
    pop,p=small_population(),model()
    base={**p,"ery.cell_release":False}
    lag={**p,"ery.release_delay_days":3.}
    same={**p,"ery.residence_elasticity":1.}
    x=[replay(pop,q,np.full(84,20.),[1,84]) for q in (base,p,lag,same)]
    assert np.median(x[1][84]["retic"]) < np.median(x[0][84]["retic"])
    np.testing.assert_allclose(x[0][84]["hb"],x[1][84]["hb"])
    np.testing.assert_allclose(x[3][84]["hb"],x[1][84]["hb"])
    assert not np.allclose(x[2][1]["hb"],x[1][1]["hb"])
    assert not np.allclose(x[3][84]["retic"],x[1][84]["retic"])
    for rec in x:
        for day in [1,84]:
            for k in ["mcv","retic","hb","anc","plt","hbf"]:
                assert np.all(rec[day][k]>0) and np.isfinite(rec[day][k]).all()


@pytest.mark.parametrize("history,days", [([],[]), ([-1.],[1]),([np.nan],[1]),([20.],[2]),
                                           ([0.],[0]),([0.,0.],[.5]),(np.ones((5,1)),[1])])
def test_invalid_history_fails_closed(history,days):
    with pytest.raises(ValueError):
        replay(small_population(),model(),history,days)


def test_dose_replay_cannot_impose_holds_or_nonadherence():
    p,pop=model(),small_population(24)
    b=simulate.baseline(pop,p,20.)
    st=simulate.make_streams(24,7,np.random.default_rng(17),extended=True)
    tab=simulate.exposure_tables(pop,p,0.,24.)
    with pytest.raises(ValueError,match="Replay needs"):
        simulate.simulate_arm(pop,p,b,tab,st,weeks=1,hu_history_mgkg=np.ones((7,24)))


def test_endpoint_integrity_and_seed_replay():
    posterior=read(POST).to_numpy()
    rows=[r for batch in range(2) for r in run_pair("reference",{},batch,0,72,posterior,model())]
    d=pd.DataFrame(rows)
    g=paired(d)
    assert g.shape[0]==2
    assert max(check_generation(g,posterior,SEEDS).values())<1e-12
    for bad in (d.iloc[1:],pd.concat([d,d]),d.assign(home_count=d.home_count+1),
                d.assign(rate_ratio=d.rate_ratio+.1),d.assign(excess_signal_pp=1.)):
        with pytest.raises(ValueError):
            paired(bad)
    g.loc[0,"emax"]+=.1
    with pytest.raises(ValueError,match="seed replay"):
        check_generation(g,posterior,SEEDS)


def test_nested_disagreement_and_variance():
    from src.publication_stats import PARAMETERS
    d=pd.DataFrame(dict(batch=1,draw=np.repeat([0,1],4),replica=np.tile(np.arange(4),2),
                        rate_ratio=[0.,0.,2.,2.,4.,4.,4.,4.],vascular_rr=1.,excess_signal_pp=0.,
                        joint=[True,True,False,False,True,True,True,True],
                        **{k:np.repeat([1.,2.],4) for k in PARAMETERS}))
    summary=nested_error(d).set_index("endpoint")
    row=summary.loc["rate_ratio"]
    assert row.mean_within_variance==pytest.approx(2/3)
    assert row.between_variance==pytest.approx(4.5-1/6)
    assert row.pairwise_joint_disagreement==pytest.approx(1/3)
    assert row.clusters_changing_joint==1
    assert summary.loc["joint","within_share"]==pytest.approx(2/3)
    with pytest.raises(ValueError,match="four"):
        nested_error(d.iloc[1:])
    d.loc[1,"lam_ref"]=1.2
    with pytest.raises(ValueError,match="parameters"):
        nested_error(d)


def test_inclusive_threshold_and_rare_event_precision():
    d=pd.DataFrame(dict(batch=1,draw=np.arange(1000),joint=False,benefit=True,risk=False,
                        rate_ratio=.75,excess_signal_pp=5.1))
    d.loc[0,["excess_signal_pp","joint","risk"]]=[5.,True,True]
    pr=precision(d,reps=50)
    assert pr["joint_hits"]==1
    assert pr["mc_high"]==pytest.approx(binomtest(1,1000).proportion_ci().high)
    assert pr["adequate"] and pr["rate_ratio_mcse_median"]==0
    assert not precision(d.iloc[:10],reps=50)["adequate"]
    grid=threshold_grid(d)
    assert len(grid)==9
    assert grid.query("limit_rr==0.75 and limit_pp==5").hits.item()==1
    with pytest.raises(ValueError,match="one row"):
        precision(pd.concat([d,d]),reps=50)


def test_matched_contrasts_and_nested_calibration_groups():
    posterior=read(POST).to_numpy()
    x=paired(pd.DataFrame([r for i in [0,1] for r in
                           run_pair("reference",{},0,i,96,posterior,model())]))
    comparisons,switches=changes(x.iloc[::-1],x,82,reps=10)
    assert all(z["max_abs_change"]==0 for z in comparisons) and switches["delta_joint_pp"]==0
    with pytest.raises(ValueError,match="paired variant"):
        changes(x.assign(simulation_seed=0),x,82,reps=10)
    large,small=quantiles(np.arange(1000))
    assert large[1]==499.5 and small.shape==(25,3) and small[1,1]==59.5
    with pytest.raises(ValueError):
        quantiles(np.arange(999))
