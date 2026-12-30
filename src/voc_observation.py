"""Observation model for latent episodes, crisis care and home pain."""
import numpy as np


def observe_episodes(intensity, latent_u, care_u, acs_u, eligible, baseline_care,
                     acs_given_care, pain_effect, engagement):
    """Thin a common latent event process into observed episode types.

    ACS is marked before care seeking, and all marked episodes are attended.
    At zero engagement the conditional probability of attendance (including
    ACS) equals baseline_care. A pure care effect changes attendance only.
    """
    latent = eligible & (latent_u < -np.expm1(-intensity))
    acs_fraction = baseline_care * acs_given_care
    routine_care = (baseline_care - acs_fraction) / (1 - acs_fraction)
    log_odds = np.log(routine_care) - np.log1p(-routine_care)
    probability = 1 / (1 + np.exp(-(log_odds - pain_effect * engagement)))
    acs = latent & (acs_u < acs_fraction)
    attended = acs | (latent & (care_u < probability))
    home = latent & ~attended
    return latent, attended, acs, home
