"""Contract-relative ensemble geometry features.

The core production features for frac_in V3 scoring.

NWS-aligned bracket membership (REMEDIATION FIX):
  NWS reports integer degrees using round-half-up. A bracket B55.5 covering
  {55, 56} settles YES for any actual temperature in [54.5, 56.5) because:
    - [54.5, 55.5) rounds to 55 (IN bracket)
    - [55.5, 56.5) rounds to 56 (IN bracket)
    - [56.5, ...) rounds to 57+ (ABOVE bracket)

  Therefore frac_in uses NWS-aligned boundaries:
    frac_in    = (1/M) Σ 1{(low - 0.5) ≤ H_m < (high + 0.5)}
    frac_above = (1/M) Σ 1{H_m ≥ (high + 0.5)}
    frac_below = (1/M) Σ 1{H_m < (low - 0.5)}

  This is a 2°F window for standard Kalshi brackets (vs the old 1°F window).

For tail contracts, frac_in = 0.0 (tails excluded from bracket ranking).

All features are computed at decision time from D-1 forecast only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# NWS rounding offset: temperature T rounds to integer N if N-0.5 <= T < N+0.5
NWS_ROUNDING_OFFSET = 0.5


@dataclass
class GeometryFeatures:
    """Full geometry feature set for one contract."""
    # Core fractions (NWS-aligned)
    frac_in: float          # fraction of members inside bracket (NWS-aligned)
    frac_above: float       # fraction above upper threshold (NWS-aligned)
    frac_below: float       # fraction below lower threshold (NWS-aligned)
    frac_outside: float     # = frac_above + frac_below

    # Normalized distances
    z_lower: float          # (lower - ens_mean) / ens_std
    z_upper: float          # (upper - ens_mean) / ens_std

    # Ensemble summary
    ens_mean: float
    ens_std: float
    n_members: int

    # Contract geometry
    mid_dist: float         # ens_mean - bracket_midpoint
    bracket_width_rel: float  # bracket_width / ens_std

    @property
    def score_frac_in(self) -> float:
        """Primary production score: ensemble concentration indicator.

        Higher frac_in indicates greater ensemble concentration inside the
        bracket. Due to systematic ensemble underdispersion (ensemble spread
        ~0.5-1.0°F std vs real forecast error ~2-4°F), high frac_in signals
        overconfidence — the bracket is less likely to settle YES than the
        raw member fraction implies.

        This is NOT a calibrated probability. The actual P(YES settles) is
        nearly flat at ~8-15% across the YES < 30c universe regardless of
        frac_in, while the ensemble implies 50-100%. The score exploits the
        gap between ensemble-implied and actual bracket membership frequency.
        """
        return self.frac_in


def compute_geometry_features(
    members: np.ndarray,
    threshold_low: float,
    threshold_high: float,
    market_type: str = "B",
    is_lower_tail: bool = False,
) -> GeometryFeatures | None:
    """Compute all geometry features for one contract.

    Args:
        members: array of member Tmax values in °F, shape (M,)
        threshold_low: lower bracket bound (integer, e.g., 55 for B55.5)
        threshold_high: upper bracket bound (integer, e.g., 56 for B55.5)
        market_type: "B" for bracket, "T" for tail
        is_lower_tail: True if tail contract is "below X"

    Bracket membership uses NWS-aligned boundaries:
        IN  = [low - 0.5, high + 0.5)   (any temp that rounds to {low, ..., high})
        This is a 2°F window for standard 2-degree Kalshi brackets.
    """
    valid = members[np.isfinite(members)]
    if len(valid) < 5:
        return None

    ens_mean = float(np.mean(valid))
    ens_std = max(float(np.std(valid, ddof=0)), 0.5)
    n = len(valid)

    if market_type == "B":
        # NWS-aligned boundaries: any temperature that rounds to {low, ..., high}
        nws_lower = threshold_low - NWS_ROUNDING_OFFSET
        nws_upper = threshold_high + NWS_ROUNDING_OFFSET
        frac_in = float(np.mean((valid >= nws_lower) & (valid < nws_upper)))
        frac_above = float(np.mean(valid >= nws_upper))
        frac_below = float(np.mean(valid < nws_lower))
        bracket_mid = (threshold_low + threshold_high) / 2
        bracket_width = nws_upper - nws_lower  # 2.0 for standard brackets
    else:
        # Tail: no validated geometry signal exists for tails.
        # frac_in = 0.0 means tails rank below all brackets.
        mid = threshold_low
        frac_in = 0.0
        frac_above = float(np.mean(valid >= mid))
        frac_below = float(np.mean(valid < mid))
        bracket_mid = mid
        bracket_width = 0.0

    z_lower = (threshold_low - ens_mean) / ens_std
    z_upper = (threshold_high - ens_mean) / ens_std
    mid_dist = ens_mean - bracket_mid
    bracket_width_rel = bracket_width / ens_std if ens_std > 0.3 else 0.0

    return GeometryFeatures(
        frac_in=frac_in,
        frac_above=frac_above,
        frac_below=frac_below,
        frac_outside=frac_above + frac_below,
        z_lower=z_lower,
        z_upper=z_upper,
        ens_mean=ens_mean,
        ens_std=ens_std,
        n_members=n,
        mid_dist=mid_dist,
        bracket_width_rel=bracket_width_rel,
    )
