"""Intraday revaluation scheduler for same-day positions.

Configurable schedule of revaluation checkpoints for positions whose
settlement date is today. Runs between the AM and PM entry windows.

Default schedule (ET):
  - 10:00 AM — mid-morning check (warming underway)
  - 1:00 PM  — early afternoon (near typical daily max)
  - 4:00 PM  — late afternoon (daily max likely determined)

These are revaluation-only checkpoints — the entry engine does NOT run.
Only the revalue + policy + market_stops pipeline executes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")


@dataclass(frozen=True)
class RevalCheckpoint:
    """A scheduled intraday revaluation checkpoint."""
    name: str
    time_et: time
    description: str


# Default intraday revaluation schedule
DEFAULT_INTRADAY_CHECKPOINTS = [
    RevalCheckpoint("mid_morning", time(10, 0), "Mid-morning: warming underway"),
    RevalCheckpoint("early_afternoon", time(13, 0), "Early afternoon: near daily max"),
    RevalCheckpoint("late_afternoon", time(16, 0), "Late afternoon: max likely set"),
]


@dataclass
class IntraDayScheduleConfig:
    """Configuration for intraday revaluation scheduling."""
    checkpoints: list[RevalCheckpoint] = field(
        default_factory=lambda: list(DEFAULT_INTRADAY_CHECKPOINTS)
    )
    # How long after a checkpoint time to still consider it active
    window_duration_minutes: float = 30.0
    # Whether intraday revaluation is enabled
    enabled: bool = True


def get_active_reval_checkpoint(
    now_et: datetime,
    config: IntraDayScheduleConfig | None = None,
) -> RevalCheckpoint | None:
    """Return the currently active revaluation checkpoint, or None.

    A checkpoint is active if current time is within [checkpoint_time,
    checkpoint_time + window_duration].
    """
    if config is None:
        config = IntraDayScheduleConfig()
    if not config.enabled:
        return None

    t = now_et.time()
    for cp in config.checkpoints:
        start = cp.time_et
        # Compute end time
        start_dt = datetime.combine(now_et.date(), start)
        end_dt = start_dt + timedelta(minutes=config.window_duration_minutes)
        end = end_dt.time()

        if start <= t <= end:
            return cp

    return None


def get_next_reval_checkpoint(
    now_et: datetime,
    config: IntraDayScheduleConfig | None = None,
) -> tuple[RevalCheckpoint | None, float]:
    """Return the next revaluation checkpoint and seconds until it opens.

    Returns:
        (checkpoint, seconds_until) or (None, 0) if no more today.
    """
    if config is None:
        config = IntraDayScheduleConfig()
    if not config.enabled:
        return None, 0.0

    t = now_et.time()
    for cp in config.checkpoints:
        if t < cp.time_et:
            target = datetime.combine(now_et.date(), cp.time_et, tzinfo=ET)
            seconds = max(0.0, (target - now_et).total_seconds())
            return cp, seconds

    return None, 0.0


def should_run_intraday_reval(
    now_et: datetime,
    last_reval_ts: datetime | None,
    config: IntraDayScheduleConfig | None = None,
    min_spacing_minutes: float = 10.0,
) -> tuple[bool, RevalCheckpoint | None]:
    """Determine if an intraday revaluation should run now.

    Args:
        now_et: Current time in ET.
        last_reval_ts: Timestamp of last revaluation (UTC).
        config: Schedule configuration.
        min_spacing_minutes: Minimum time between revaluations.

    Returns:
        (should_run, checkpoint) — True if a checkpoint is active and
        enough time has elapsed since the last revaluation.
    """
    if config is None:
        config = IntraDayScheduleConfig()

    cp = get_active_reval_checkpoint(now_et, config)
    if cp is None:
        return False, None

    # Check spacing
    if last_reval_ts is not None:
        elapsed = (datetime.now(ZoneInfo("UTC")) - last_reval_ts).total_seconds()
        if elapsed < min_spacing_minutes * 60:
            return False, cp

    return True, cp
