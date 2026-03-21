"""Tests that risk controls actually halt trading when limits are breached.

These tests verify that the system fails CLOSED — if a limit is hit,
no more orders are accepted until the condition clears.
"""
import pytest
from uwam.risk.limits import RiskLimits
from uwam.config.remediated import RemediatedConfig


class TestDailyLossLimit:
    def test_stops_after_daily_loss(self):
        config = RemediatedConfig(daily_loss_limit=100.0)
        limits = RiskLimits(config=config)
        limits.peak_equity = 1000.0

        # Record a loss
        limits.daily_pnl = -95.0
        ok, reason = limits.can_trade("NYC", 25.0)
        assert ok is True  # -95 < -100 limit

        # Record more loss
        limits.daily_pnl = -105.0
        ok, reason = limits.can_trade("NYC", 25.0)
        assert ok is False
        assert "daily_loss" in reason.lower()

    def test_resets_on_new_day(self):
        from datetime import date
        config = RemediatedConfig(daily_loss_limit=100.0)
        limits = RiskLimits(config=config)
        limits.peak_equity = 1000.0

        limits.daily_pnl = -105.0
        ok, _ = limits.can_trade("NYC", 25.0)
        assert ok is False

        limits.reset_daily(date(2026, 3, 19))
        ok, _ = limits.can_trade("NYC", 25.0)
        assert ok is True


class TestKillSwitch:
    def test_kills_on_drawdown(self):
        config = RemediatedConfig(kill_switch_drawdown_pct=25.0)
        limits = RiskLimits(config=config)
        limits.peak_equity = 1000.0
        limits.cumulative_pnl = -260.0  # equity = 740, DD = 26% > 25%

        ok, reason = limits.can_trade("NYC", 25.0)
        assert ok is False
        assert "kill" in reason.lower() or "drawdown" in reason.lower()

    def test_no_kill_within_limit(self):
        config = RemediatedConfig(kill_switch_drawdown_pct=25.0)
        limits = RiskLimits(config=config)
        limits.peak_equity = 1000.0
        limits.cumulative_pnl = -200.0  # equity = 800, DD = 20% < 25%

        ok, _ = limits.can_trade("NYC", 25.0)
        assert ok is True


class TestNotionalLimits:
    def test_daily_notional_cap(self):
        config = RemediatedConfig(max_daily_notional=500.0)
        limits = RiskLimits(config=config)
        limits.peak_equity = 1000.0

        # Use 480 of 500 daily notional
        limits.record_trade("NYC", 480.0)
        ok, reason = limits.can_trade("NYC", 25.0)
        # 480 + 25 = 505 > 500
        assert ok is False
        assert "daily_notional" in reason.lower()

    def test_city_notional_cap(self):
        config = RemediatedConfig(max_city_notional=200.0)
        limits = RiskLimits(config=config)
        limits.peak_equity = 1000.0

        limits.record_trade("NYC", 190.0)
        ok, reason = limits.can_trade("NYC", 15.0)
        # NYC: 190 + 15 = 205 > 200
        assert ok is False
        assert "city" in reason.lower()

    def test_different_city_ok(self):
        config = RemediatedConfig(max_city_notional=200.0)
        limits = RiskLimits(config=config)
        limits.peak_equity = 1000.0

        limits.record_trade("NYC", 190.0)
        ok, _ = limits.can_trade("Chicago", 25.0)
        # Chicago has 0 notional used
        assert ok is True
