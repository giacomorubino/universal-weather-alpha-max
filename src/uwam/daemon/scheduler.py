"""Trading window scheduler — when to trade, how long to sleep.

Two windows per day, timed to freshest ECMWF ensemble data:
  Secondary (AM): 4:30-5:30 AM ET — 00z ECMWF (~8.5h age), targets today
  Primary   (PM): 5:50-6:30 PM ET — 12z ECMWF (~10h age), targets tomorrow
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")


@dataclass(frozen=True)
class TradingWindow:
    """A named trading window with start/end times (ET)."""
    name: str
    start: time      # ET, inclusive
    end: time        # ET, inclusive
    target_offset_days: int  # 0 = today's contracts, 1 = tomorrow's


# 00z ECMWF arrives ~4:30 AM ET. Trade today's contracts.
SECONDARY = TradingWindow("secondary_am", time(4, 30), time(5, 30), target_offset_days=0)

# 12z ECMWF arrives ~5:50 PM ET. Trade tomorrow's contracts.
PRIMARY = TradingWindow("primary_pm", time(17, 50), time(18, 30), target_offset_days=1)

# Ordered chronologically within a day.
WINDOWS = [SECONDARY, PRIMARY]


def get_active_window(now_et: datetime) -> TradingWindow | None:
    """Return the currently active trading window, or None if outside all windows."""
    t = now_et.time()
    for w in WINDOWS:
        if w.start <= t <= w.end:
            return w
    return None


def seconds_until_next_window(now_et: datetime) -> float:
    """Seconds until the next trading window opens.

    If currently inside a window, returns 0.
    """
    t = now_et.time()
    today = now_et.date()

    # Check if we're in a window right now
    for w in WINDOWS:
        if w.start <= t <= w.end:
            return 0.0

    # Find next window (today or tomorrow)
    for w in WINDOWS:
        if t < w.start:
            target = datetime.combine(today, w.start, tzinfo=ET)
            return max(0.0, (target - now_et).total_seconds())

    # All windows passed today — next is first window tomorrow
    tomorrow = today + timedelta(days=1)
    target = datetime.combine(tomorrow, WINDOWS[0].start, tzinfo=ET)
    return max(0.0, (target - now_et).total_seconds())


def next_window_description(now_et: datetime) -> str:
    """Human-readable description of the next trading window."""
    t = now_et.time()

    for w in WINDOWS:
        if w.start <= t <= w.end:
            return f"{w.name} (NOW, until {w.end.strftime('%I:%M %p')} ET)"

    for w in WINDOWS:
        if t < w.start:
            return f"{w.name} ({w.start.strftime('%I:%M %p')} ET today)"

    return f"{WINDOWS[0].name} ({WINDOWS[0].start.strftime('%I:%M %p')} ET tomorrow)"
