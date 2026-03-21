"""Settlement window computation — Local Standard Time midnight-to-midnight.

Kalshi settles daily high temperature on the NWS CLI product, which uses
midnight-to-midnight in Local Standard Time (NOT local clock time during DST).

During DST:
  - Local Standard Time is 1 hour behind local clock time
  - Settlement window runs from 1:00 AM to 12:59:59 AM next day (clock time)
  - Example: 12:30 AM CDT on March 11 = 11:30 PM CST = still March 10's window

During Standard Time:
  - Settlement window runs from midnight to 11:59:59 PM (clock = LST)

Phoenix (America/Phoenix):
  - Arizona does NOT observe DST
  - Always midnight to midnight MST (UTC-7)

This module replaces the buggy settlement_window_utc() in stations/registry.py
which used local clock midnight (wrong during DST).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo


@dataclass(frozen=True)
class SettlementWindow:
    """UTC boundaries for a Kalshi settlement day."""
    city: str
    target_date: date
    window_start_utc: datetime  # inclusive
    window_end_utc: datetime    # exclusive: [start, end)
    is_dst_active: bool
    standard_utc_offset_hours: float
    clock_start_local: str      # human-readable local clock start


def compute_settlement_window(
    city: str,
    tz_name: str,
    target_date: date,
) -> SettlementWindow:
    """Compute the settlement window for a city/date in UTC.

    The window is midnight-to-midnight in Local Standard Time.
    We find the standard (non-DST) UTC offset by checking January 1 of
    the target year, which is guaranteed to be in standard time for all
    US timezones.

    Returns SettlementWindow with UTC boundaries as [start, end) half-open interval.
    """
    tz = ZoneInfo(tz_name)

    # Get standard time offset (Jan 1 is always in standard time for US zones)
    jan1 = datetime(target_date.year, 1, 1, tzinfo=tz)
    standard_offset = jan1.utcoffset()
    assert standard_offset is not None, f"Cannot determine UTC offset for {tz_name}"

    standard_offset_hours = standard_offset.total_seconds() / 3600.0

    # Midnight LST on target_date, expressed in UTC
    # midnight_lst = target_date 00:00:00 LST
    # midnight_lst_utc = midnight_lst - standard_offset
    midnight_lst_utc = (
        datetime(target_date.year, target_date.month, target_date.day, tzinfo=timezone.utc)
        - standard_offset
    )
    window_end_utc = midnight_lst_utc + timedelta(hours=24)

    # Determine if DST is active on this date
    local_noon = datetime(
        target_date.year, target_date.month, target_date.day, 12, 0, tzinfo=tz
    )
    actual_offset = local_noon.utcoffset()
    assert actual_offset is not None
    is_dst = actual_offset != standard_offset

    # Human-readable local clock start time
    local_start = midnight_lst_utc.replace(tzinfo=timezone.utc).astimezone(tz)
    clock_start_str = local_start.strftime("%I:%M %p %Z")

    return SettlementWindow(
        city=city,
        target_date=target_date,
        window_start_utc=midnight_lst_utc,
        window_end_utc=window_end_utc,
        is_dst_active=is_dst,
        standard_utc_offset_hours=standard_offset_hours,
        clock_start_local=clock_start_str,
    )


def is_within_settlement_window(
    obs_time_utc: datetime,
    window: SettlementWindow,
) -> bool:
    """Check if an observation time falls within the settlement window.

    Convention: [start, end) — start inclusive, end exclusive.
    """
    # Ensure UTC-aware comparison
    if obs_time_utc.tzinfo is None:
        obs_time_utc = obs_time_utc.replace(tzinfo=timezone.utc)
    start = window.window_start_utc
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    end = window.window_end_utc
    if end.tzinfo is None:
        end = end.replace(tzinfo=timezone.utc)
    return start <= obs_time_utc < end


def settlement_window_hours_utc(
    tz_name: str,
    target_date: date,
) -> tuple[datetime, datetime]:
    """Return (start_utc, end_utc) for the settlement day.

    Convenience function for forecast extraction windowing.
    Uses Local Standard Time midnight-to-midnight.
    """
    w = compute_settlement_window("", tz_name, target_date)
    return w.window_start_utc, w.window_end_utc
