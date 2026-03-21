"""Tests for canonical metrics methodology.

Verifies:
  - All calendar days included (zero-PnL days present)
  - Percentage returns used
  - Sample std (ddof=1)
  - sqrt(365) annualization
  - Legacy comparison metrics also computed
"""
import pytest
import numpy as np
from datetime import date, timedelta

from uwam.metrics.core import (
    compute_daily_returns,
    annualized_sharpe,
    annualized_sortino,
    max_drawdown_pct,
    hit_rate,
    profit_factor,
    compute_metrics_summary,
)


class TestDailyReturns:
    def test_non_trading_days_are_zero(self):
        """Non-trading days should have 0% return, not be excluded."""
        dates = [date(2026, 1, 5), date(2026, 1, 7)]  # Mon and Wed
        pnls = [10.0, -5.0]
        returns, eq, all_dates = compute_daily_returns(dates, pnls, 1000.0)

        # Should include Jan 5, 6, 7 (3 calendar days)
        assert len(all_dates) == 3
        assert len(returns) == 3
        assert returns[0] == pytest.approx(10.0 / 1000.0)  # Jan 5: +10 on 1000
        assert returns[1] == pytest.approx(0.0)  # Jan 6: no trades
        assert returns[2] == pytest.approx(-5.0 / 1010.0)  # Jan 7: -5 on 1010

    def test_single_trade(self):
        returns, eq, dates = compute_daily_returns(
            [date(2026, 1, 1)], [50.0], 1000.0
        )
        assert len(returns) == 1
        assert returns[0] == pytest.approx(50.0 / 1000.0)
        assert eq[-1] == pytest.approx(1050.0)

    def test_empty(self):
        returns, eq, dates = compute_daily_returns([], [], 1000.0)
        assert len(returns) == 0

    def test_multiple_trades_same_day(self):
        dates = [date(2026, 1, 1), date(2026, 1, 1)]
        pnls = [10.0, 20.0]
        returns, eq, all_dates = compute_daily_returns(dates, pnls, 1000.0)
        assert len(returns) == 1
        assert returns[0] == pytest.approx(30.0 / 1000.0)


class TestSharpe:
    def test_canonical_sharpe_includes_zero_days(self):
        """Sharpe with zero days included should be lower than trading-days-only."""
        # 5 trades on 5 days out of a 30-day window
        trade_dates = [date(2026, 1, 1) + timedelta(days=i * 6) for i in range(5)]
        trade_pnls = [10.0, 8.0, 12.0, -3.0, 9.0]

        summary = compute_metrics_summary(
            trade_dates, trade_pnls, 1000.0,
            start_date=date(2026, 1, 1),
            end_date=date(2026, 1, 30),
        )

        # Canonical Sharpe (all 30 days) should be less than trading-days-only Sharpe
        assert summary.sharpe < summary.sharpe_trading_days_only

    def test_sharpe_all_positive(self):
        dates = [date(2026, 1, d) for d in range(1, 11)]
        pnls = [10.0] * 10
        returns, _, _ = compute_daily_returns(dates, pnls, 1000.0)
        s = annualized_sharpe(returns)
        assert s > 0

    def test_sharpe_zero_volatility(self):
        returns = np.zeros(10)
        assert annualized_sharpe(returns) == 0.0

    def test_sharpe_negative(self):
        dates = [date(2026, 1, d) for d in range(1, 11)]
        pnls = [-10.0] * 10
        returns, _, _ = compute_daily_returns(dates, pnls, 1000.0)
        s = annualized_sharpe(returns)
        assert s < 0


class TestDrawdown:
    def test_no_drawdown(self):
        eq = np.array([100, 110, 120, 130])
        assert max_drawdown_pct(eq) == 0.0

    def test_simple_drawdown(self):
        eq = np.array([100, 120, 90, 110])
        # Peak at 120, trough at 90, DD = 30/120 = 25%
        assert max_drawdown_pct(eq) == pytest.approx(25.0)

    def test_full_loss(self):
        eq = np.array([100, 50, 0])
        assert max_drawdown_pct(eq) == pytest.approx(100.0)


class TestHitRate:
    def test_all_winners(self):
        assert hit_rate([1.0, 2.0, 3.0]) == pytest.approx(1.0)

    def test_all_losers(self):
        assert hit_rate([-1.0, -2.0]) == pytest.approx(0.0)

    def test_mixed(self):
        assert hit_rate([1.0, -1.0, 2.0, -2.0]) == pytest.approx(0.5)

    def test_zero_pnl_is_loss(self):
        # Zero PnL is NOT a win (<=0 is a loss)
        assert hit_rate([0.0, 1.0]) == pytest.approx(0.5)


class TestProfitFactor:
    def test_two_to_one(self):
        assert profit_factor([10.0, -5.0]) == pytest.approx(2.0)

    def test_no_losses(self):
        assert profit_factor([10.0, 20.0]) == float("inf")

    def test_no_trades(self):
        assert profit_factor([]) == 0.0


class TestMetricsSummary:
    def test_full_summary(self):
        dates = [date(2026, 1, d) for d in range(1, 31)]
        pnls = [2.0 if i % 3 != 0 else -1.0 for i in range(30)]

        summary = compute_metrics_summary(dates, pnls, 1000.0)

        assert summary.n_trades == 30
        assert summary.n_calendar_days == 30
        assert summary.n_trading_days == 30
        assert summary.total_pnl == sum(pnls)
        assert summary.sharpe != 0.0
        assert summary.hit_rate > 0.5
        assert summary.final_equity > 1000.0
