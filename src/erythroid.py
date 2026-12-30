"""Erythroid calibration using steady-state turnover and reticulocyte counts.

The two HbF groups represent circulating hemoglobin mass, including newly
released cells. The reticulocyte state tracks the portion still detectable
as reticulocytes. It does not add a second source of circulating Hb.
"""
import numpy as np
from scipy.optimize import brentq


# Quinn et al. reported these moments across 13 labeling studies in 11
# individuals with HbSS. These are calibration targets, not a validation set.
# https://doi.org/10.1002/ajh.24562
SURVIVAL_MEAN_DAYS = 31.9
SURVIVAL_SD_DAYS = 12.0

# Approximate MCH (pg) as 0.333 * MCV (fL), i.e., constant MCHC of
# 33.3 g/dL. This ratio is compatible with the marginal medians in Paule
# et al. Table 3 before and six months after HU (30/90 and 37/111).
# https://pmc.ncbi.nlm.nih.gov/articles/PMC3118100/
MCH_PER_MCV = 1.0 / 3.0

# Approximate scale for peripheral maturation. Individual effective residence
# times are implied by the baseline balance and need independent assessment.
# Franco et al. observed a roughly 24 h half disappearance of circulating
# labeled sickle reticulocytes. In a single exponential model this would
# imply a mean near 1.44 d. The 2 d scale is a modeling reference and any
# change to it can be offset by the fitted scale parameter.
# https://pmc.ncbi.nlm.nih.gov/articles/PMC508864/
REFERENCE_RESIDENCE_DAYS = 2.0

# Fit to the two survival moments using the 1,847 HbSS profiles in the
# 2,000-person reference cohort saved in revised/virtual_population.csv.
DEFAULT_ARC_WEIGHT = 0.7198986183669134
DEFAULT_SURVIVAL_SCALE = 1.0820595492134948


def _turnover_inputs(pop, loss_low, loss_high, fraction_high):
    """Return legacy and ARC-implied lifetimes and the ARC hemoglobin mass."""
    hb = np.asarray(pop["hb"], dtype=float)
    retic = np.asarray(pop["retic"], dtype=float)
    mcv = np.asarray(pop["mcv"], dtype=float)
    for lab in (hb, retic, mcv):
        if np.any(~np.isfinite(lab) | (lab <= 0.0)):
            raise ValueError("Hb, absolute reticulocyte count and MCV must be positive and finite")
    # Convert (10^9 cells/L * pg Hb/cell) to g/dL with a factor of 10^-4.
    retic_hb = retic * (MCH_PER_MCV * mcv) * 1e-4
    mean_instantaneous_loss = (1.0 - fraction_high) * loss_low + fraction_high * loss_high
    if np.any(~np.isfinite(mean_instantaneous_loss) | (mean_instantaneous_loss <= 0.0)):
        raise ValueError("Baseline loss must be positive and finite")
    legacy_life = 1.0 / mean_instantaneous_loss
    arc_life = REFERENCE_RESIDENCE_DAYS * hb / retic_hb
    return legacy_life, arc_life, retic_hb


def _uncalibrated_lifespan(legacy_life, arc_life, weight):
    return legacy_life * (arc_life / SURVIVAL_MEAN_DAYS) ** weight


def calibrate_baseline_loss(pop, loss_low, loss_high, fraction_high):
    """Fit the ARC exponent and lifespan scale in a fixed reference HbSS cohort.

    Only the mean and SD of direct isotope lifetimes enter this fit. Baseline
    HbF, mean cell volume, hemoglobin and ARC are virtual-population inputs.
    The fit conditions on that population and uses no observed follow-up
    or treatment response. Apply the resulting constants across trial draws.
    """
    legacy_life, arc_life, _ = _turnover_inputs(pop, loss_low, loss_high, fraction_high)
    selected = np.asarray(pop["genotype"]) == 0
    if selected.sum() < 2:
        raise ValueError("At least two reference HbSS subjects are required")
    legacy_life, arc_life = legacy_life[selected], arc_life[selected]

    def cv_residual(weight):
        life = _uncalibrated_lifespan(legacy_life, arc_life, weight)
        return life.std(ddof=1) / life.mean() - SURVIVAL_SD_DAYS / SURVIVAL_MEAN_DAYS

    weight = brentq(cv_residual, 0.0, 2.0)
    scale = SURVIVAL_MEAN_DAYS / _uncalibrated_lifespan(legacy_life, arc_life, weight).mean()
    return {"ery.survival_arc_weight": float(weight), "ery.survival_scale": float(scale)}


def baseline_loss(pop, loss_low, loss_high, fraction_high, p):
    """Return individual multiplier on both loss hazards and ARC residence time.

    At steady state, Hb production equals Hb loss. Dividing turnover flux
    (g/dL/day) by Hb per cell (g/dL per 10^9 cells/L) gives release into the
    detectable reticulocyte state in 10^9 cells/L/day. Steady ARC equals
    release rate times effective residence. During follow-up the residence
    is fixed within each individual and ARC relaxes toward release × residence.
    """
    legacy_life, arc_life, retic_hb = _turnover_inputs(pop, loss_low, loss_high, fraction_high)
    weight = float(p.get("ery.survival_arc_weight", DEFAULT_ARC_WEIGHT))
    scale = float(p.get("ery.survival_scale", DEFAULT_SURVIVAL_SCALE))
    if not ((np.isfinite(weight) and weight >= 0.0) and (np.isfinite(scale) and scale > 0.0)):
        raise ValueError("Survival scale must be positive and ARC exponent nonnegative")
    life = scale * _uncalibrated_lifespan(legacy_life, arc_life, weight)
    residence = life * retic_hb / pop["hb"]
    return legacy_life / life, residence
