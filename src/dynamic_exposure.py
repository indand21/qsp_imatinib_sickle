"""Time-varying oral imatinib exposure for daily QSP simulations.

The oral depot and central amount follow the one-compartment PK model of
Widmer et al. (PMC1885072) with apparent clearance and volume. Red-cell drug
is an effect-site concentration driven by unbound plasma, with no feedback to
systemic mass balance. The optional metabolite multiplier is an exposure
equivalent and has no independent kinetics.
"""

import numpy as np
from scipy.signal import lfilter
from scipy.special import exprel

from . import exposure


class ImatinibPK:
    """Vectorized state for one cohort on a once- or twice-daily schedule.

    All subjects start without imatinib. Call `step` once per day with the
    actual doses taken, incorporating adherence and planned treatment holds.
    Each dose is added to the oral depot at its scheduled hour. Gut and
    central amounts are advanced analytically. Unbound plasma is evaluated
    at grid points and interpolated linearly to advance the red-cell state.
    Effects are averaged over the day for use by the daily QSP model.
    """

    def __init__(self, pop, p, dose_mg, tau_h, cl_scale=1.0, *, step_h=1.0):
        if tau_h not in (12.0, 24.0):
            raise ValueError("Expected a 12- or 24-hour imatinib schedule")
        if not np.isfinite(dose_mg) or dose_mg < 0.0:
            raise ValueError("Imatinib dose must be a finite nonnegative amount")
        if not np.isfinite(step_h) or not 0.0 < step_h <= 12.0:
            raise ValueError("Exposure grid step must be positive and at most 12 hours")
        half_steps = round(12.0 / step_h)
        if not np.isclose(half_steps * step_h, 12.0, atol=1e-10, rtol=0.0):
            raise ValueError("Exposure grid step must divide 12 hours")

        self._p = dict(p)
        self.dose_mg = float(dose_mg)
        self.tau_h = float(tau_h)
        self.cl = np.asarray(pop["im_cl"], float) * cl_scale * p.get("im.cyp3a_scale", 1.0)
        self.volume = np.asarray(pop["im_v"], float).copy()
        self.agp = np.asarray(pop["agp"], float).copy()
        if (self.cl.ndim != 1 or not self.cl.size or
                self.cl.shape != self.volume.shape or self.cl.shape != self.agp.shape):
            raise ValueError("Clearance, volume and AGP must be matching one-dimensional arrays")
        for name, values in (("clearance", self.cl), ("volume", self.volume), ("AGP", self.agp)):
            if not np.isfinite(values).all() or np.any(values <= 0.0):
                raise ValueError(f"Imatinib {name} must be finite and positive")

        self.gut_mg = np.zeros_like(self.cl)
        self.central_mg = np.zeros_like(self.cl)
        self.rbc_umol = np.zeros_like(self.cl)

        ka = float(p["im.ka"])
        krbc = float(p["rbc.ke"]) / 24.0
        if not np.isfinite([ka, krbc]).all() or ka <= 0.0 or krbc <= 0.0:
            raise ValueError("Absorption and red-cell equilibration rates must be finite and positive")
        t = self._time = np.linspace(0.0, 24.0, 2 * half_steps + 1)
        self._half_steps = half_steps
        kel = (self.cl / self.volume)[:, None]
        self._gut_decay = np.exp(-ka * t)
        self._central_decay = np.exp(-kel * t)
        # Stable divided difference at equal absorption and elimination rates.
        self._gut_to_central = (ka * np.exp(-np.minimum(ka, kel) * t)
                                * t * exprel(-np.abs(kel - ka) * t))

        x = krbc * (24.0 / (t.size - 1))
        self._rbc_decay = np.exp(-x)
        gain = -np.expm1(-x)
        # The equation integrates a linearly varying unbound concentration
        # with weights on its left and right endpoints.
        right = x * (0.5 - x / 6.0 + x * x / 24.0) if x < 1e-4 else 1.0 - exprel(-x)
        self._rbc_weights = p["rbc.K"] * np.array([gain - right, right])

        model = p.get("im_bind_model", "power")
        if model == "haouala":
            self._linear_unbound = None
        elif model in ("power", "constant_clu"):
            fu = exposure.im_unbound_fraction_power(self.agp, p) if model == "power" else p["im.fu"]
            self._linear_unbound = np.broadcast_to(
                fu * (1000.0 / p["im.mw"]) * (1.0 + p.get("im.met_frac", 0.0)), self.cl.shape
            )
        else:
            raise ValueError(f"Unknown imatinib binding model {model}")

    def step(self, dose_taken, second_dose_taken=None):
        """Advance one day and return time averages for each subject.

        `dose_taken` and `second_dose_taken` can be Boolean scalars or
        subject masks. The latter is required at a 12-hour interval. Output
        concentrations `u_mean` and `c_rbc` are in µmol/L. The outputs
        `ebar` and `epain` are fractional effects. `c_tot_mean` is in mg/L
        and uses the exact parent-drug area under the curve over the day.
        """
        morning = self.dose_mg * np.broadcast_to(np.asarray(dose_taken, bool), self.cl.shape)
        evening = 0.0
        if self.tau_h == 12.0:
            if second_dose_taken is None:
                raise ValueError("The 12-hour schedule needs a separate evening dose mask")
            evening = self.dose_mg * np.broadcast_to(np.asarray(second_dose_taken, bool), self.cl.shape)
        elif second_dose_taken is not None:
            raise ValueError("The 24-hour schedule has a single daily dose")

        gut_start = self.gut_mg + morning
        central_start = self.central_mg
        central = (central_start[:, None] * self._central_decay
                   + gut_start[:, None] * self._gut_to_central)
        self.gut_mg = gut_start * self._gut_decay[-1]
        if self.tau_h == 12.0:
            central[:, self._half_steps:] += evening[:, None] * self._gut_to_central[:, :self._half_steps + 1]
            self.gut_mg += evening * self._gut_decay[self._half_steps]
        self.central_mg = central[:, -1].copy()
        # Integrated mass balance in the apparent PK system. Effect-site drug
        # concentration is excluded since this is a one-way effect-site model.
        eliminated = (gut_start - self.gut_mg + evening) + (central_start - self.central_mg)
        total_mean = np.maximum(eliminated, 0.0) / (24.0 * self.cl)
        central /= self.volume[:, None]
        if self._linear_unbound is None:
            unbound = exposure.compute_unbound_profile(central, self.agp, self._p)
            u_mean = np.trapezoid(unbound, self._time, axis=1) / 24.0
        else:
            unbound = central * self._linear_unbound[:, None]
            u_mean = total_mean * self._linear_unbound

        left_weight, right_weight = self._rbc_weights
        drive = left_weight * unbound[:, :-1] + right_weight * unbound[:, 1:]
        rbc, _ = lfilter([1.0], [1.0, -self._rbc_decay], drive, axis=1,
                         zi=self._rbc_decay * self.rbc_umol[:, None])
        rbc = np.column_stack((self.rbc_umol, rbc))
        self.rbc_umol = rbc[:, -1].copy()
        p = self._p
        return {
            "c_tot_mean": total_mean,
            "u_mean": u_mean,
            "c_rbc": np.trapezoid(rbc, self._time, axis=1) / 24.0,
            "ebar": p["mem.emax"] * np.trapezoid(rbc / (p["mem.ec50"] + rbc), self._time, axis=1) / 24.0,
            "epain": np.trapezoid(unbound / (p["ev.pain_ec50"] + unbound), self._time, axis=1) / 24.0,
        }
