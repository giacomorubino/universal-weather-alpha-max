"""Observation-aware overrides for same-day weather positions.

Uses realized weather path information to assess danger to held NO bracket positions.
Rule-based, conservative, replayable. No black-box models.

For a held NO on bracket [L, U):
  - danger rises if running max approaches or enters the bracket
  - danger rises if current temp is rising with time left
  - danger falls if observed path is cooler and decaying with little time left

The observation layer is logged separately so we can assess whether it
added value or just created noise.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ObservationState:
    """Current weather observation state for a city."""
    city: str
    observation_ts_utc: str = ""
    current_temp_f: float | None = None
    running_max_f: float | None = None
    # Slope of temperature over recent hours (°F/hour, positive = warming)
    temp_slope_f_per_hour: float | None = None
    hours_remaining: float | None = None  # hours until settlement window closes


@dataclass
class DangerAssessment:
    """Danger assessment for a held NO bracket position based on observations."""
    danger_score: float = 0.0           # 0.0 = safe, 1.0 = maximum danger
    contradiction: bool = False          # True = observations contradict entry thesis
    components: dict[str, float] | None = None  # individual score components
    reason: str = ""

    @property
    def is_dangerous(self) -> bool:
        return self.danger_score >= 0.7

    @property
    def is_mildly_concerning(self) -> bool:
        return 0.4 <= self.danger_score < 0.7


def compute_bracket_danger(
    obs: ObservationState,
    bracket_low: float,
    bracket_high: float,
) -> DangerAssessment:
    """Compute danger score for a held NO bracket position.

    For a NO bet on B55.5 (covers {55, 56}):
      - NWS bracket IN window: [54.5, 56.5)
      - Danger rises as running max or current temp approaches this window
      - With enough time left, warming can push into the bracket

    Components:
      1. running_max_proximity: how close is the running max to bracket interior?
      2. current_temp_proximity: how close is current temp?
      3. warming_risk: positive slope + time remaining
      4. time_pressure: less time = less danger (can't warm further)

    Returns:
        DangerAssessment with score in [0, 1]
    """
    # NWS-aligned bracket boundaries
    nws_lower = bracket_low - 0.5
    nws_upper = bracket_high + 0.5

    components = {}

    # Default: no observation data → no danger assessment possible
    if obs.running_max_f is None and obs.current_temp_f is None:
        return DangerAssessment(
            danger_score=0.0,
            reason="no_observation_data",
            components={},
        )

    # ── Component 1: Running max proximity to bracket ──
    # If running max is already inside bracket, HIGH danger (YES could settle)
    if obs.running_max_f is not None:
        if nws_lower <= obs.running_max_f < nws_upper:
            # Already inside bracket — very dangerous for NO
            components["running_max_inside"] = 1.0
        elif obs.running_max_f >= nws_upper:
            # Above bracket — bracket already missed (for NO: depends on direction)
            # Actually, running max ABOVE bracket means the high is above,
            # so for a bracket bet, it's ABOVE and bracket doesn't settle YES
            # This is GOOD for NO (unless it comes back into bracket, unlikely for daily max)
            components["running_max_inside"] = 0.0
        else:
            # Below bracket — how close?
            gap = nws_lower - obs.running_max_f
            # 0°F gap = very close (danger 0.8), 5°F gap = safe (danger 0.0)
            components["running_max_inside"] = max(0.0, min(0.8, 1.0 - gap / 5.0))
    else:
        components["running_max_inside"] = 0.0

    # ── Component 2: Current temp proximity ──
    if obs.current_temp_f is not None:
        if nws_lower <= obs.current_temp_f < nws_upper:
            components["current_temp_inside"] = 0.7
        elif obs.current_temp_f >= nws_upper:
            components["current_temp_inside"] = 0.0  # above bracket, less concerning
        else:
            gap = nws_lower - obs.current_temp_f
            components["current_temp_inside"] = max(0.0, min(0.6, 0.8 - gap / 4.0))
    else:
        components["current_temp_inside"] = 0.0

    # ── Component 3: Warming risk ──
    # Positive slope + time remaining = potential to reach bracket
    warming_risk = 0.0
    if (obs.temp_slope_f_per_hour is not None
            and obs.hours_remaining is not None
            and obs.current_temp_f is not None):
        if obs.temp_slope_f_per_hour > 0:
            # Project forward: could current temp + warming reach bracket?
            projected_max = obs.current_temp_f + obs.temp_slope_f_per_hour * obs.hours_remaining
            if projected_max >= nws_lower:
                # Could reach bracket
                warming_risk = min(0.5, obs.temp_slope_f_per_hour / 4.0)  # 4°F/hr = max
        else:
            # Cooling — this is GOOD for NO
            warming_risk = 0.0
    components["warming_risk"] = warming_risk

    # ── Component 4: Time pressure (inverse) ──
    # Less time remaining = less danger (max is mostly determined)
    if obs.hours_remaining is not None:
        if obs.hours_remaining <= 1.0:
            time_factor = 0.2  # almost done, not much can change
        elif obs.hours_remaining <= 3.0:
            time_factor = 0.5
        elif obs.hours_remaining <= 6.0:
            time_factor = 0.8
        else:
            time_factor = 1.0  # lots of time, full weight
    else:
        time_factor = 0.7  # conservative default
    components["time_factor"] = time_factor

    # ── Combine into danger score ──
    # Weighted combination; running max inside is strongest signal
    raw_danger = (
        0.40 * components["running_max_inside"]
        + 0.25 * components["current_temp_inside"]
        + 0.20 * components["warming_risk"]
        + 0.15 * time_factor * max(components["running_max_inside"],
                                    components["current_temp_inside"])
    )
    danger_score = min(1.0, max(0.0, raw_danger))

    # Contradiction flag: observations strongly suggest bracket WILL settle YES
    contradiction = (
        components["running_max_inside"] >= 0.9
        or (danger_score >= 0.7 and time_factor <= 0.5)
    )

    reason_parts = []
    if components["running_max_inside"] >= 0.9:
        reason_parts.append("running_max_inside_bracket")
    if warming_risk >= 0.3:
        reason_parts.append("significant_warming_potential")
    if components["current_temp_inside"] >= 0.5:
        reason_parts.append("current_temp_near_bracket")
    if not reason_parts:
        reason_parts.append("no_significant_danger")

    return DangerAssessment(
        danger_score=danger_score,
        contradiction=contradiction,
        components=components,
        reason="; ".join(reason_parts),
    )
