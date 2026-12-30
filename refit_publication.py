"""Reproduce the inherited calibration inputs without overwriting archived results."""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
import pandas as pd
from joblib import parallel_config

from src import calibration, simulate, adult_hu, params, erythroid, vpop
from src.publication_model import ROOT, FIT, fit_dose_response


def main(out):
    out.mkdir(parents=True,exist_ok=True)
    p = params.default_params()
    status = []
    def compare(label, actual, expected, tol=1e-8):
        actual, expected = np.asarray(actual),np.asarray(expected)
        if actual.shape != expected.shape:
            raise ValueError(f"{label}: dimensions differ")
        d = np.max(np.abs(actual-expected))
        status.append(dict(check=label,max_abs_diff=d,tolerance=tol,passed=d<=tol))

    with parallel_config(backend="loky",inner_max_num_threads=1):
        result = calibration.run_sustain_mcmc(p,n_chains=4,n_tune=1400,n_draws=2800,n_crn=12000,seed=20261229)
    saved = ROOT/"revised"
    post = result["posterior_draws"]
    post.to_csv(out/"reproduced_posterior.csv",index=False)
    compare("stored joint posterior",post,pd.read_csv(saved/"mcmc_posterior_draws.csv",float_precision="round_trip"))
    med = result["posterior_medians"]
    old = json.loads((saved/"run_metadata.json").read_text(encoding="utf-8"))["calibration"]
    for k in med:
        compare(k, med[k], old[k])
    pop = vpop.build_population(2000,p,med["lam_ref"],med["frailty_shape"],np.random.default_rng(20261228))
    target = pd.read_csv(saved/"virtual_population.csv",float_precision="round_trip")
    compare("reference cohort",pd.DataFrame({k:pop[k] for k in target}),target)
    b = simulate.baseline(pop,p,p["des.hu_mgkg"])
    loss = [b["k_"+key+"_i"]+p["ery.kD"]*b["init"]["D_"+key] for key in ("low","high")]
    survival = erythroid.calibrate_baseline_loss(pop,*loss,b["phi_high0"])
    stored = json.loads((ROOT/"implementation"/"hu_fit.json").read_text(encoding="utf-8"))
    p.update(survival)
    p["erythroid_model"] = "reticulocyte_residence"
    fitted, _, info = adult_hu.calibrate_adult_hu(p,n=600,seed=4201)
    if not info["optimizer_success"]:
        raise RuntimeError("Prior adult HU calibration did not converge")
    for key,value in survival.items():
        compare(key,value,stored["survival_fit"][key])
    for key,value in fitted.items():
        compare("earlier "+key,value,stored["parameters"][key])
    mcv,_ = fit_dose_response()
    for k,v in mcv["parameters"].items():
        compare("current "+k,v,json.loads(FIT.read_text(encoding="utf-8"))["parameters"][k])
    table = pd.DataFrame(status)
    table.to_csv(out/"calibration_check.csv",index=False)
    print(table.to_string(index=False))
    if not table.passed.all():
        raise ValueError("Differences detected. Check the calibration versions and software.")


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"publication"/"refit")
    main(parser.parse_args().out)
