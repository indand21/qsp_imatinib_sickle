"""
Parameter uncertainty priors for Monte Carlo draws.

Priors use assumed uncertainty around source-motivated reference values
(HU CL, imatinib CL transfer to SCA, protein binding) with explicitly wide
assumptions for unidentifiable parameters (Band 3 Emax/EC50, red-cell partition K,
biomarker-to-VOC slope beta_S/beta_D, imatinib marrow sensitivity, interaction omega).
"""
import numpy as np

SPEC = {
    "mem.emax":      ("uniform",    0.0,   1.0,   "continuous near-zero to full inhibition, exact zero tested separately"),
    "mem.ec50":      ("loguniform", 0.2,  20.0,   "umol/L intracellular EC50; brackets 5 uM buffer assay"),
    "rbc.K":         ("loguniform", 0.5,  20.0,   "red-cell:unbound-plasma partition, varied independently of fu"),
    "ev.beta_S":     ("uniform",   -0.20,  0.80,  "assumed log-rate per SD of simulated susceptibility, including harm"),
    "ev.beta_D_ratio":("uniform",   0.40,  1.20,  "ratio beta_D / beta_S (decouples injury vs sickling translation)"),
    "anc.supp_im":   ("uniform",    0.70,  1.00,  "further steady-state ANC fraction at reference imatinib exposure"),
    "plt.supp_im":   ("uniform",    0.80,  1.00,  "further steady-state platelet fraction at reference exposure"),
    "ery.supp_im":   ("uniform",    0.85,  1.00,  "direct erythroid flux multiplier at reference exposure with Hb fixed"),
    "marrow.omega":  ("uniform",   -0.40,  1.00,  "HU-imatinib marrow interaction: attenuated (-0.4) to potentiated (+1.0)"),
    "im.fu":         ("loguniform", 0.025, 0.10,  "unbound plasma fraction (0.5x to 2x of Gleevec 5% label value)"),
    "hu.cl":         ("lognormal",  8.42,  0.15,  "L/h/70kg hybrid HU CL/F, assumed log-scale SD 0.15"),
    "__im_cl_scale": ("loguniform", 0.50,  2.00,  "multiplier on Widmer oncology imatinib CL for SCA transfer uncertainty"),
}


def draw(rng):
    out = {}
    for k, (kind, a, b, _) in SPEC.items():
        if kind == "uniform":
            out[k] = float(rng.uniform(a, b))
        elif kind == "loguniform":
            out[k] = float(np.exp(rng.uniform(np.log(a), np.log(b))))
        else:
            out[k] = float(a * np.exp(rng.normal(0.0, b)))
    ratio = out.pop("ev.beta_D_ratio")
    out["ev.beta_D"] = float(ratio * out["ev.beta_S"])
    return out


def spec_table():
    import pandas as pd
    return pd.DataFrame([{"parameter": k, "distribution": v[0], "lower_or_loc": v[1],
                          "upper_or_cv": v[2], "note": v[3]} for k, v in SPEC.items()])
