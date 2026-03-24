"""Staleness detection — classify data freshness for position management.

Classifies forecast, observation, and quote freshness into four levels.
Same-day contracts have much tighter freshness requirements than next-day.

Thresholds are conservative defaults, not optimized.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

from uwam.positions.models import StalenessClass, PositionCategory


@dataclass(frozen=True)
class StalenessConfig:
    """Freshness thresholds. All times in their natural units."""

    # Forecast staleness (hours)
    # Next-day: 12z ECMWF at 5:50 PM for tomorrow → 12-18h old by settlement
    # Same-day: 00z at 4:30 AM for today → stale by afternoon
    forecast_fresh_hours_next_day: float = 14.0
    forecast_aging_hours_next_day: float = 20.0
    forecast_stale_hours_next_day: float = 30.0

    forecast_fresh_hours_same_day: float = 6.0
    forecast_aging_hours_same_day: float = 10.0
    forecast_stale_hours_same_day: float = 14.0

    # Observation staleness (minutes) — same-day only
    observation_fresh_minutes: float = 30.0
    observation_aging_minutes: float = 60.0
    observation_stale_minutes: float = 120.0

    # Quote staleness (seconds)
    quote_fresh_seconds: float = 60.0
    quote_aging_seconds: float = 300.0
    quote_stale_seconds: float = 600.0


DEFAULT_STALENESS_CONFIG = StalenessConfig()


def classify_forecast_staleness(
    forecast_age_hours: float | None,
    position_category: str,
    config: StalenessConfig = DEFAULT_STALENESS_CONFIG,
) -> StalenessClass:
    """Classify forecast freshness."""
    if forecast_age_hours is None:
        return StalenessClass.UNTRUSTWORTHY

    if position_category == PositionCategory.SAME_DAY.value:
        if forecast_age_hours <= config.forecast_fresh_hours_same_day:
            return StalenessClass.FRESH
        elif forecast_age_hours <= config.forecast_aging_hours_same_day:
            return StalenessClass.AGING
        elif forecast_age_hours <= config.forecast_stale_hours_same_day:
            return StalenessClass.STALE
        else:
            return StalenessClass.UNTRUSTWORTHY
    else:
        if forecast_age_hours <= config.forecast_fresh_hours_next_day:
            return StalenessClass.FRESH
        elif forecast_age_hours <= config.forecast_aging_hours_next_day:
            return StalenessClass.AGING
        elif forecast_age_hours <= config.forecast_stale_hours_next_day:
            return StalenessClass.STALE
        else:
            return StalenessClass.UNTRUSTWORTHY


def classify_observation_staleness(
    observation_age_minutes: float | None,
    config: StalenessConfig = DEFAULT_STALENESS_CONFIG,
) -> StalenessClass:
    """Classify observation freshness (same-day only)."""
    if observation_age_minutes is None:
        return StalenessClass.UNTRUSTWORTHY

    if observation_age_minutes <= config.observation_fresh_minutes:
        return StalenessClass.FRESH
    elif observation_age_minutes <= config.observation_aging_minutes:
        return StalenessClass.AGING
    elif observation_age_minutes <= config.observation_stale_minutes:
        return StalenessClass.STALE
    else:
        return StalenessClass.UNTRUSTWORTHY


def classify_quote_staleness(
    quote_age_seconds: float | None,
    config: StalenessConfig = DEFAULT_STALENESS_CONFIG,
) -> StalenessClass:
    """Classify quote freshness."""
    if quote_age_seconds is None:
        return StalenessClass.UNTRUSTWORTHY

    if quote_age_seconds <= config.quote_fresh_seconds:
        return StalenessClass.FRESH
    elif quote_age_seconds <= config.quote_aging_seconds:
        return StalenessClass.AGING
    elif quote_age_seconds <= config.quote_stale_seconds:
        return StalenessClass.STALE
    else:
        return StalenessClass.UNTRUSTWORTHY


# Staleness severity ordering for combining multiple classifications
_SEVERITY = {
    StalenessClass.FRESH: 0,
    StalenessClass.AGING: 1,
    StalenessClass.STALE: 2,
    StalenessClass.UNTRUSTWORTHY: 3,
}


def combine_staleness(*classes: StalenessClass) -> StalenessClass:
    """Return the worst (most stale) classification among inputs."""
    if not classes:
        return StalenessClass.UNTRUSTWORTHY
    worst = max(classes, key=lambda c: _SEVERITY[c])
    return worst


def classify_overall_staleness(
    forecast_age_hours: float | None,
    observation_age_minutes: float | None,
    quote_age_seconds: float | None,
    position_category: str,
    config: StalenessConfig = DEFAULT_STALENESS_CONFIG,
) -> tuple[StalenessClass, StalenessClass, StalenessClass, StalenessClass]:
    """Classify all staleness dimensions and return overall.

    Returns:
        (forecast_class, observation_class, quote_class, overall_class)

    For next-day positions, observation staleness is ignored (FRESH assumed).
    """
    fc = classify_forecast_staleness(forecast_age_hours, position_category, config)
    qc = classify_quote_staleness(quote_age_seconds, config)

    if position_category == PositionCategory.SAME_DAY.value:
        oc = classify_observation_staleness(observation_age_minutes, config)
        overall = combine_staleness(fc, oc, qc)
    else:
        oc = StalenessClass.FRESH  # observations not relevant for next-day
        overall = combine_staleness(fc, qc)

    return fc, oc, qc, overall
