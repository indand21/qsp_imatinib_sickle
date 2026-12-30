"""Generate a matrix-paired design and precision calculations before observing donor data."""
import itertools
import json
from math import ceil

import numpy as np
import pandas as pd
from scipy.stats import t, chi2, binom

from src import exposure, priors
from src.publication_model import ROOT, model

LAB = ROOT / "publication" / "assay"
SEED = 758021
SCALES = ("washed", "autologous_plasma")
IDENTITY = "donor_id pair_id batch_id matrix condition elapsed_h nominal_umol_L replicate_id"
FIELDS = (IDENTITY + " aliquot_code total_parent_umol_L free_parent_umol_L free_lloq_umol_L "
          "pellet_parent_pmol packed_rbc_uL residual_extracellular_uL rbc_lloq_umol_L "
          "phospho_band3 total_band3 pos_mmHg ei_min ei_max recovery_fraction hemolysis_fraction "
          "blank_pass exclude_reason").split()
META = ("donor_id pair_id genotype stable_hu_flag hu_mgkg_day time_since_transfusion_days "
        "hbf_pct hb_g_dL mcv_fL retic_1e9_L albumin_g_L agp_g_L hematocrit_fraction collection_to_assay_min "
        "never_transfused_flag clinician_eligible_flag").split()
LIMITS = {
    "time_h": 4., "exposure_error_cv": .10, "minimum_replicates": 2,
    "max_vehicle_cv": .15, "max_drug_ratio_cv": .20, "min_positive_inhibition": .50,
    "min_recovery_fraction": .8, "max_recovery_fraction": 1.2,
    "max_hemolysis_fraction": .02, "min_donors": 6, "max_exposure_ratio": 4.,
    "min_inhibition": .10, "target_halfwidth": .10, "min_free_coverage": .80,
}


def exposure_reference():
    """Illustrative 24-hour steady dosing average, mixing virtual subjects and parameter draws."""
    v = pd.read_csv(ROOT / "revised" / "virtual_population.csv", float_precision="round_trip")
    rng = np.random.default_rng(SEED)
    q = model()
    output = []
    for index in range(400):
        theta = priors.draw(rng)
        sample = v.iloc[rng.integers(0, len(v), 400)]
        p = {**q, **theta}
        cl = sample.im_cl.to_numpy() * p["__im_cl_scale"]
        agp = sample.agp.to_numpy()
        # 100 mg every 12 hours. At steady state the integral of input
        # over the dosing interval equals clearance times AUC.
        total = (100. / (12.*cl)) * 1000. / p["im.mw"]
        free = total * exposure.im_unbound_fraction_power(agp, p)
        output.append(np.array([total, free, free*p["rbc.K"]]))
    combined = np.concatenate(output, axis=1)
    probs = [.01, .05, .10, .25, .5, .75, .90, .95, .99]
    table = pd.DataFrame(np.quantile(combined, probs, axis=1),
                         columns=["total_umol_L", "free_umol_L", "effect_site_umol_L"])
    table.insert(0, "quantile", probs)
    return table


def donor_count(sd, precision=.10, assurance=.8, usable=.85):
    """Normal paired differences. Plan for the sampling variability of the observed SD."""
    if not (sd > 0 and precision > 0 and 0 < assurance < 1 and 0 < usable <= 1):
        raise ValueError("Invalid design assumptions")
    for n in range(6, 10001):
        df = n-1
        probability = chi2.cdf(df*n*(precision/(sd*t.ppf(.975,df)))**2, df)
        if probability >= assurance:
            # Separate 90% assurance of retaining the requisite complete pairs.
            recruit = ceil(n/usable)
            while binom.sf(n-1, recruit, usable) < .90:
                recruit += 1
            return dict(paired_sd=sd, target_halfwidth=precision, complete_pairs=n,
                        probability_width_given_n=probability, usable_probability=usable,
                        plan_donors=recruit, probability_retain_n=binom.sf(n-1,recruit,usable))
    raise ValueError("Precision target outside supported sample sizes")


def allocation(n=8, seed=SEED):
    """Randomize measurement order within coded donor blocks. The unmasked file stays with the coordinator."""
    rng = np.random.default_rng(seed)
    rows = []
    used = set()
    for i in range(1, n+1):
        donor = f"BLOCK{i:02}"
        block = []
        for matrix in SCALES:
            concentrations = ([.005, .015, .03, .06, .12, .25, 1., 5.] if matrix == "washed"
                              else [.10, .30, .60, 1.2, 2.4, 5., 10., 20.])
            levels = [("vehicle", 0.), ("positive_control", 0.)] + [("drug", x) for x in concentrations]
            for (condition, dose), rep in itertools.product(levels, (1, 2)):
                block.append(dict(donor_id=donor, pair_id="visit1", batch_id=f"B{i:02}", matrix=matrix,
                                  condition=condition, elapsed_h=4., nominal_umol_L=dose, replicate_id=f"R{rep}"))
        rng.shuffle(block)
        for j, item in enumerate(block, 1):
            code = f"X{rng.integers(10**6, 10**7):07}"
            while code in used:
                code = f"X{rng.integers(10**6, 10**7):07}"
            used.add(code)
            rows.append(dict(**item, aliquot_code=code, order_in_batch=j))
    df = pd.DataFrame(rows)
    if not df.aliquot_code.is_unique:
        raise RuntimeError("Aliquot code collision")
    return df


def time_course(design, seed=SEED+1):
    """Optional diagnostic at earlier times with controls on the same donors."""
    rng = np.random.default_rng(seed)
    g = design[(design.condition != "drug") |
               ((design.matrix == "washed") & design.nominal_umol_L.isin([.03,.06,5.])) |
               ((design.matrix == "autologous_plasma") & design.nominal_umol_L.isin([.60,1.2,5.]))]
    early = pd.concat([g.assign(elapsed_h=x) for x in (1., 2.)], ignore_index=True)
    early["aliquot_code"] = [f"T{x:05d}" for x in rng.permutation(len(early))]
    early = early.sort_values(["batch_id","elapsed_h","aliquot_code"])
    early["order_in_batch"] = early.groupby(["batch_id","elapsed_h"]).cumcount() + 1
    return early


def main():
    LAB.mkdir(exist_ok=True, parents=True)
    reference = exposure_reference()
    reference.to_csv(LAB / "exposure_grid.csv", index=False)
    limits = dict(LIMITS, reference_free_umol_L=float(f"{reference.loc[reference['quantile']==.5, 'free_umol_L'].iloc[0]:.1g}"))
    (LAB / "criteria.json").write_text(json.dumps(limits, indent=2)+"\n", encoding="utf-8")
    plan = pd.DataFrame([donor_count(sd) for sd in (.10,.15,.20,.25,.30)])
    plan.to_csv(LAB / "donor_precision.csv", index=False)
    design = allocation()
    design.to_csv(LAB / "coordinator_key.csv", index=False)
    measurements = ["aliquot_code","batch_id","order_in_batch"] + FIELDS[FIELDS.index("total_parent_umol_L"):]
    design.reindex(columns=measurements).to_csv(LAB / "masked_readout.csv", index=False)
    early = time_course(design)
    early.to_csv(LAB / "optional_kinetics_key.csv", index=False)
    early.reindex(columns=["elapsed_h"]+measurements).to_csv(LAB / "optional_kinetics_readout.csv", index=False)
    design.reindex(columns=FIELDS).to_csv(LAB / "assay_template.csv", index=False)
    design[["donor_id","pair_id"]].drop_duplicates().reindex(columns=META).to_csv(
        LAB / "donor_template.csv", index=False)
    print(reference.round(4).to_string(index=False))
    print(plan.round(3).to_string(index=False))
    print("Planned common free concentration", limits["reference_free_umol_L"])


if __name__ == "__main__":
    main()
