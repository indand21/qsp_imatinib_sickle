"""First events in the simulator's discrete-time observation process."""
import numpy as np


def first_event(res, key, mask=None):
    """Return Aalen-Johansen cumulative incidence and day of crossing 50%.

    Observation spans days 1..obs_days. Withdrawal censors at the end of
    the last observed day. Death prevents observation on the following day
    and competes with that day's first events. A death after an event is
    irrelevant. Withdrawal must be independent for a marginal interpretation.
    """
    sel = slice(None) if mask is None else mask
    t = np.asarray(res[key][sel], dtype=int)
    last = np.asarray(res["obs_days"][sel], dtype=int)
    if not t.size:
        return np.nan, np.nan
    occurred = t > 0
    if np.any(t > last) or np.any(last < 0):
        raise ValueError("Event lies outside observed follow-up")
    competing = ~occurred & np.asarray(res["deaths"][sel], dtype=bool)
    exit_day = np.where(occurred, t, last + competing)
    if not exit_day.any():
        return np.nan, np.nan
    # People censored on day d remain in the risk set on day d.
    risk = np.bincount(exit_day)[::-1].cumsum()[::-1]
    events = np.bincount(t[occurred], minlength=risk.size)
    deaths = np.bincount(exit_day[competing], minlength=risk.size)
    stay_free = 1.0 - (events + deaths) / risk
    before = np.r_[1.0, np.cumprod(stay_free[:-1])]
    cif = np.cumsum(before * events / risk)
    reached = np.flatnonzero(cif >= 0.5 - 1e-14)
    return float(cif[-1]), float(reached[0]) if reached.size else np.nan


def signal_risk(res, mask):
    """First scheduled signal incidence in the selected baseline risk set."""
    return first_event(res, "signal_day", mask)[0]
