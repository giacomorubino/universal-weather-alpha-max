"""Exhaustive tests for settlement window computation.

Tests DST transitions, standard time, Phoenix non-DST, midnight boundaries,
and all US timezone regions. Verifies the fix for the clock-midnight DST bug.
"""
import pytest
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from uwam.contracts.settlement_window import (
    SettlementWindow,
    compute_settlement_window,
    is_within_settlement_window,
    settlement_window_hours_utc,
)


# ──────────────────────────────────────────────
# Helper
# ──────────────────────────────────────────────

def utc(year, month, day, hour=0, minute=0, second=0):
    return datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc)


# ──────────────────────────────────────────────
# Standard time (winter) — all US zones
# ──────────────────────────────────────────────

class TestStandardTime:
    """During standard time, LST midnight = clock midnight."""

    def test_eastern_winter(self):
        # NYC, Jan 15 — EST = UTC-5
        w = compute_settlement_window("NYC", "America/New_York", date(2026, 1, 15))
        assert w.window_start_utc == utc(2026, 1, 15, 5, 0)  # midnight EST = 05:00 UTC
        assert w.window_end_utc == utc(2026, 1, 16, 5, 0)
        assert w.is_dst_active is False

    def test_central_winter(self):
        # Chicago, Jan 15 — CST = UTC-6
        w = compute_settlement_window("Chicago", "America/Chicago", date(2026, 1, 15))
        assert w.window_start_utc == utc(2026, 1, 15, 6, 0)
        assert w.window_end_utc == utc(2026, 1, 16, 6, 0)
        assert w.is_dst_active is False

    def test_mountain_winter(self):
        # Denver, Jan 15 — MST = UTC-7
        w = compute_settlement_window("Denver", "America/Denver", date(2026, 1, 15))
        assert w.window_start_utc == utc(2026, 1, 15, 7, 0)
        assert w.window_end_utc == utc(2026, 1, 16, 7, 0)
        assert w.is_dst_active is False

    def test_pacific_winter(self):
        # Seattle, Jan 15 — PST = UTC-8
        w = compute_settlement_window("Seattle", "America/Los_Angeles", date(2026, 1, 15))
        assert w.window_start_utc == utc(2026, 1, 15, 8, 0)
        assert w.window_end_utc == utc(2026, 1, 16, 8, 0)
        assert w.is_dst_active is False


# ──────────────────────────────────────────────
# DST active (summer) — critical bug test
# ──────────────────────────────────────────────

class TestDSTActive:
    """During DST, settlement window STILL uses standard time offset.
    This is the fix for the clock-midnight bug in registry.py.
    """

    def test_eastern_summer(self):
        # NYC, Jul 15 — EDT = UTC-4, but settlement uses EST = UTC-5
        w = compute_settlement_window("NYC", "America/New_York", date(2026, 7, 15))
        assert w.window_start_utc == utc(2026, 7, 15, 5, 0)  # midnight EST, NOT midnight EDT (04:00)
        assert w.window_end_utc == utc(2026, 7, 16, 5, 0)
        assert w.is_dst_active is True

    def test_central_summer(self):
        # Chicago, Jul 15 — CDT = UTC-5, settlement uses CST = UTC-6
        w = compute_settlement_window("Chicago", "America/Chicago", date(2026, 7, 15))
        assert w.window_start_utc == utc(2026, 7, 15, 6, 0)  # midnight CST, NOT midnight CDT (05:00)
        assert w.window_end_utc == utc(2026, 7, 16, 6, 0)
        assert w.is_dst_active is True

    def test_mountain_summer(self):
        # Denver, Jul 15 — MDT = UTC-6, settlement uses MST = UTC-7
        w = compute_settlement_window("Denver", "America/Denver", date(2026, 7, 15))
        assert w.window_start_utc == utc(2026, 7, 15, 7, 0)
        assert w.window_end_utc == utc(2026, 7, 16, 7, 0)
        assert w.is_dst_active is True

    def test_pacific_summer(self):
        # LA, Jul 15 — PDT = UTC-7, settlement uses PST = UTC-8
        w = compute_settlement_window("LA", "America/Los_Angeles", date(2026, 7, 15))
        assert w.window_start_utc == utc(2026, 7, 15, 8, 0)
        assert w.window_end_utc == utc(2026, 7, 16, 8, 0)
        assert w.is_dst_active is True


# ──────────────────────────────────────────────
# DST transition days
# ──────────────────────────────────────────────

class TestDSTTransitions:
    """2026 DST: spring forward Mar 8, fall back Nov 1."""

    def test_spring_forward_day(self):
        # Mar 8, 2026 — DST starts at 2:00 AM local
        # Settlement window should still use standard time
        w = compute_settlement_window("Chicago", "America/Chicago", date(2026, 3, 8))
        assert w.window_start_utc == utc(2026, 3, 8, 6, 0)  # midnight CST
        assert w.window_end_utc == utc(2026, 3, 9, 6, 0)
        # DST is active by noon on Mar 8
        assert w.is_dst_active is True

    def test_day_before_spring_forward(self):
        # Mar 7, 2026 — still standard time
        w = compute_settlement_window("Chicago", "America/Chicago", date(2026, 3, 7))
        assert w.window_start_utc == utc(2026, 3, 7, 6, 0)
        assert w.window_end_utc == utc(2026, 3, 8, 6, 0)
        assert w.is_dst_active is False

    def test_fall_back_day(self):
        # Nov 1, 2026 — DST ends at 2:00 AM local
        w = compute_settlement_window("Chicago", "America/Chicago", date(2026, 11, 1))
        assert w.window_start_utc == utc(2026, 11, 1, 6, 0)  # midnight CST
        assert w.window_end_utc == utc(2026, 11, 2, 6, 0)
        # By noon on Nov 1, we're back in standard time
        assert w.is_dst_active is False

    def test_day_before_fall_back(self):
        # Oct 31, 2026 — still DST
        w = compute_settlement_window("Chicago", "America/Chicago", date(2026, 10, 31))
        assert w.window_start_utc == utc(2026, 10, 31, 6, 0)  # midnight CST (not CDT!)
        assert w.window_end_utc == utc(2026, 11, 1, 6, 0)
        assert w.is_dst_active is True


# ──────────────────────────────────────────────
# Phoenix (no DST)
# ──────────────────────────────────────────────

class TestPhoenixNoDST:
    """Arizona does not observe DST. Always MST = UTC-7."""

    def test_phoenix_winter(self):
        w = compute_settlement_window("Phoenix", "America/Phoenix", date(2026, 1, 15))
        assert w.window_start_utc == utc(2026, 1, 15, 7, 0)
        assert w.window_end_utc == utc(2026, 1, 16, 7, 0)
        assert w.is_dst_active is False

    def test_phoenix_summer(self):
        # Phoenix should still be UTC-7 in summer
        w = compute_settlement_window("Phoenix", "America/Phoenix", date(2026, 7, 15))
        assert w.window_start_utc == utc(2026, 7, 15, 7, 0)
        assert w.window_end_utc == utc(2026, 7, 16, 7, 0)
        assert w.is_dst_active is False

    def test_phoenix_on_spring_forward_day(self):
        # Mar 8 — Phoenix doesn't spring forward
        w = compute_settlement_window("Phoenix", "America/Phoenix", date(2026, 3, 8))
        assert w.window_start_utc == utc(2026, 3, 8, 7, 0)
        assert w.is_dst_active is False


# ──────────────────────────────────────────────
# Window membership
# ──────────────────────────────────────────────

class TestWindowMembership:
    def test_start_inclusive(self):
        w = compute_settlement_window("Chicago", "America/Chicago", date(2026, 7, 15))
        # Exactly at window start → IN
        assert is_within_settlement_window(w.window_start_utc, w) is True

    def test_end_exclusive(self):
        w = compute_settlement_window("Chicago", "America/Chicago", date(2026, 7, 15))
        # Exactly at window end → OUT
        assert is_within_settlement_window(w.window_end_utc, w) is False

    def test_one_second_before_end(self):
        w = compute_settlement_window("Chicago", "America/Chicago", date(2026, 7, 15))
        just_before = w.window_end_utc - timedelta(seconds=1)
        assert is_within_settlement_window(just_before, w) is True

    def test_one_second_before_start(self):
        w = compute_settlement_window("Chicago", "America/Chicago", date(2026, 7, 15))
        just_before = w.window_start_utc - timedelta(seconds=1)
        assert is_within_settlement_window(just_before, w) is False

    def test_mid_day(self):
        w = compute_settlement_window("NYC", "America/New_York", date(2026, 7, 15))
        noon_utc = utc(2026, 7, 15, 16, 0)  # noon EDT = 16:00 UTC
        assert is_within_settlement_window(noon_utc, w) is True


# ──────────────────────────────────────────────
# Verify the OLD bug would give wrong answers
# ──────────────────────────────────────────────

class TestOldBugDemonstration:
    """Show that using clock midnight (the old registry.py bug) gives different
    results than LST midnight during DST."""

    def test_clock_midnight_differs_from_lst_during_dst(self):
        """During CDT, clock midnight is 05:00 UTC, but LST midnight is 06:00 UTC."""
        tz = ZoneInfo("America/Chicago")
        target = date(2026, 7, 15)

        # OLD (buggy) approach: datetime with tzinfo=tz gives clock midnight
        clock_midnight = datetime(2026, 7, 15, tzinfo=tz)
        clock_midnight_utc = clock_midnight.astimezone(ZoneInfo("UTC"))
        # During CDT, this is 05:00 UTC

        # NEW (correct) approach: LST midnight
        w = compute_settlement_window("Chicago", "America/Chicago", target)
        # This should be 06:00 UTC (midnight CST)

        assert clock_midnight_utc.hour == 5   # CDT midnight = 05:00 UTC
        assert w.window_start_utc.hour == 6   # CST midnight = 06:00 UTC
        assert clock_midnight_utc != w.window_start_utc  # They differ!


# ──────────────────────────────────────────────
# Window is always exactly 24 hours
# ──────────────────────────────────────────────

class TestWindowDuration:
    def test_standard_time_24h(self):
        w = compute_settlement_window("NYC", "America/New_York", date(2026, 1, 15))
        duration = w.window_end_utc - w.window_start_utc
        assert duration == timedelta(hours=24)

    def test_dst_still_24h(self):
        w = compute_settlement_window("NYC", "America/New_York", date(2026, 7, 15))
        duration = w.window_end_utc - w.window_start_utc
        assert duration == timedelta(hours=24)

    def test_spring_forward_day_24h(self):
        # Even on DST transition, the LST window is exactly 24h
        w = compute_settlement_window("NYC", "America/New_York", date(2026, 3, 8))
        duration = w.window_end_utc - w.window_start_utc
        assert duration == timedelta(hours=24)

    def test_fall_back_day_24h(self):
        w = compute_settlement_window("NYC", "America/New_York", date(2026, 11, 1))
        duration = w.window_end_utc - w.window_start_utc
        assert duration == timedelta(hours=24)


# ──────────────────────────────────────────────
# Convenience function
# ──────────────────────────────────────────────

class TestConvenienceFunction:
    def test_settlement_window_hours_utc(self):
        start, end = settlement_window_hours_utc("America/Chicago", date(2026, 7, 15))
        assert start == utc(2026, 7, 15, 6, 0)
        assert end == utc(2026, 7, 16, 6, 0)
