"""V3 Tmax interpolation — quadratic peak recovery from 3-hourly snapshots.

For each ensemble member, finds the local temperature maximum within the
settlement window, then fits a quadratic through the 3 neighboring points
to estimate the sub-snapshot peak.

Guardrails:
  - curvature must be negative (concave down)
  - vertex must lie within the local interval
  - uplift capped at min(2.0°F, 0.75 × local amplitude)
  - fallback to raw snapshot max when uncertain
"""
from __future__ import annotations

import numpy as np


def quadratic_interp_peak(
    times_h: np.ndarray,
    temps: np.ndarray,
    max_uplift_f: float = 2.0,
) -> tuple[float, float, bool]:
    """Estimate sub-snapshot peak using local quadratic interpolation.

    Args:
        times_h: lead times in hours, shape (N,)
        temps: temperatures for one member in °F, shape (N,)
        max_uplift_f: maximum allowed uplift over raw max

    Returns:
        (interpolated_max, raw_max, used_interpolation)
    """
    raw_max = float(np.nanmax(temps))
    j = int(np.nanargmax(temps))

    if j == 0 or j == len(temps) - 1:
        return raw_max, raw_max, False

    t0, t1, t2 = times_h[j - 1], times_h[j], times_h[j + 1]
    T0, T1, T2 = temps[j - 1], temps[j], temps[j + 1]

    if np.isnan(T0) or np.isnan(T1) or np.isnan(T2):
        return raw_max, raw_max, False

    denom = (t0 - t1) * (t0 - t2) * (t1 - t2)
    if abs(denom) < 1e-12:
        return raw_max, raw_max, False

    a = (t2 * (T1 - T0) + t1 * (T0 - T2) + t0 * (T2 - T1)) / denom
    b = (t2 * t2 * (T0 - T1) + t1 * t1 * (T2 - T0) + t0 * t0 * (T1 - T2)) / denom

    if a >= 0:
        return raw_max, raw_max, False

    t_star = -b / (2 * a)
    if t_star < t0 or t_star > t2:
        return raw_max, raw_max, False

    c = T1 - a * t1 * t1 - b * t1
    T_star = a * t_star * t_star + b * t_star + c

    uplift = T_star - raw_max
    local_amp = max(T0, T1, T2) - min(T0, T1, T2)
    uplift_cap = min(max_uplift_f, 0.75 * local_amp) if local_amp > 0 else max_uplift_f

    if uplift < -0.01 or uplift > uplift_cap:
        return raw_max, raw_max, False

    return float(T_star), raw_max, True
