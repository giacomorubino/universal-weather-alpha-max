"""Canonical performance metrics — statistically honest methodology.

Methodology choices (non-negotiable for all production reporting):
  1. ALL calendar days included (forward-fill equity on non-trading days)
  2. Percentage returns (not dollar PnL)
  3. Sample std (ddof=1)
  4. sqrt(365) annualization (calendar days, matching the return series)
  5. Drawdown computed on equity curve including all calendar days

Alternative metrics (dollar Sharpe, trading-days-only) are available
but MUST be labeled as "alternative" and never used in headline reporting.

This replaces the inflated methodology in replay/engine.py which:
  - excluded zero-PnL days (inflating mean, deflating std)
  - used population std (ddof=0)
  - used dollar PnL instead of returns
  - used sqrt(252) annualization
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np


def compute_daily_returns(
    trade_dates: list[date],
    trade_pnls: list[float],
    bankroll: float,
    start_date: date | None = None,
    end_date: date | None = None,
) -> tuple[np.ndarray, np.ndarray, list[date]]:
    """Compute daily percentage returns over ALL calendar days.

    Returns:
        (daily_returns, equity_curve, all_dates)

    Convention:
      - equity[0] = bankroll (day before first trade or start_date)
      - equity[d] = equity[d-1] + sum(pnl for trades on date d)
      - return[d] = (equity[d] - equity[d-1]) / equity[d-1]
      - Non-trading days have return = 0.0
    """
    if not trade_dates or not trade_pnls:
        return np.array([]), np.array([bankroll]), []

    # Aggregate PnL by date
    daily_pnl: dict[date, float] = {}
    for d, pnl in zip(trade_dates, trade_pnls):
        daily_pnl[d] = daily_pnl.get(d, 0.0) + pnl

    # Date range
    if start_date is None:
        start_date = min(trade_dates)
    if end_date is None:
        end_date = max(trade_dates)

    # Build all calendar days
    all_dates = []
    d = start_date
    while d <= end_date:
        all_dates.append(d)
        d += timedelta(days=1)

    # Build equity curve and returns
    equity = np.zeros(len(all_dates) + 1)
    equity[0] = bankroll
    returns = np.zeros(len(all_dates))

    for i, d in enumerate(all_dates):
        pnl = daily_pnl.get(d, 0.0)
        equity[i + 1] = equity[i] + pnl
        if equity[i] > 0:
            returns[i] = pnl / equity[i]
        else:
            returns[i] = 0.0

    return returns, equity[1:], all_dates


def annualized_sharpe(daily_returns: np.ndarray) -> float:
    """Annualized Sharpe ratio — canonical methodology.

    Uses: sample std (ddof=1), sqrt(365) annualization, all calendar days.
    """
    if len(daily_returns) < 2:
        return 0.0
    std = float(np.std(daily_returns, ddof=1))
    if std == 0:
        return 0.0
    return float(np.mean(daily_returns) / std * np.sqrt(365))


def annualized_sortino(daily_returns: np.ndarray) -> float:
    """Annualized Sortino ratio using downside deviation."""
    if len(daily_returns) < 2:
        return 0.0
    downside = daily_returns[daily_returns < 0]
    if len(downside) == 0:
        return float("inf") if np.mean(daily_returns) > 0 else 0.0
    downside_std = float(np.std(downside, ddof=1))
    if downside_std == 0:
        return 0.0
    return float(np.mean(daily_returns) / downside_std * np.sqrt(365))


def max_drawdown_pct(equity_curve: np.ndarray) -> float:
    """Maximum drawdown as percentage of peak equity."""
    if len(equity_curve) == 0:
        return 0.0
    peak = np.maximum.accumulate(equity_curve)
    drawdown = (peak - equity_curve) / np.where(peak > 0, peak, 1.0)
    return float(np.max(drawdown) * 100)


def hit_rate(pnls: list[float]) -> float:
    """Fraction of trades with positive PnL."""
    if not pnls:
        return 0.0
    return sum(1 for p in pnls if p > 0) / len(pnls)


def profit_factor(pnls: list[float]) -> float:
    """Gross profit / gross loss. Returns inf if no losses."""
    gross_profit = sum(p for p in pnls if p > 0)
    gross_loss = sum(abs(p) for p in pnls if p < 0)
    if gross_loss == 0:
        return float("inf") if gross_profit > 0 else 0.0
    return gross_profit / gross_loss


def avg_win(pnls: list[float]) -> float:
    wins = [p for p in pnls if p > 0]
    return float(np.mean(wins)) if wins else 0.0


def avg_loss(pnls: list[float]) -> float:
    losses = [p for p in pnls if p <= 0]
    return float(np.mean(losses)) if losses else 0.0


def ev_per_trade(pnls: list[float]) -> float:
    return float(np.mean(pnls)) if pnls else 0.0


@dataclass
class MetricsSummary:
    """Complete performance metrics bundle."""
    n_trades: int
    n_trading_days: int
    n_calendar_days: int
    total_pnl: float
    sharpe: float               # canonical: all-calendar-day, pct returns, ddof=1, sqrt(365)
    sortino: float
    max_drawdown_pct: float
    hit_rate: float
    profit_factor: float
    avg_win: float
    avg_loss: float
    ev_per_trade: float
    final_equity: float
    # Alternative (labeled clearly)
    sharpe_trading_days_only: float  # for comparison with legacy numbers
    sharpe_dollar_pnl: float        # for comparison with legacy numbers

    def label(self) -> str:
        return (
            f"Trades: {self.n_trades} | Days: {self.n_calendar_days} "
            f"({self.n_trading_days} trading)\n"
            f"PnL: ${self.total_pnl:,.2f} | Final: ${self.final_equity:,.2f}\n"
            f"Sharpe: {self.sharpe:.3f} (canonical) | {self.sharpe_trading_days_only:.3f} (trading-days-only)\n"
            f"Sortino: {self.sortino:.3f} | MaxDD: {self.max_drawdown_pct:.1f}%\n"
            f"Hit: {self.hit_rate:.1%} | PF: {self.profit_factor:.2f} | EV/trade: ${self.ev_per_trade:.4f}"
        )


def compute_metrics_summary(
    trade_dates: list[date],
    trade_pnls: list[float],
    bankroll: float,
    start_date: date | None = None,
    end_date: date | None = None,
) -> MetricsSummary:
    """Compute the full canonical metrics suite."""
    # Canonical: all calendar days
    daily_ret, eq_curve, all_dates = compute_daily_returns(
        trade_dates, trade_pnls, bankroll, start_date, end_date
    )

    # Trading-days-only daily PnL (for comparison)
    daily_pnl_map: dict[date, float] = {}
    for d, pnl in zip(trade_dates, trade_pnls):
        daily_pnl_map[d] = daily_pnl_map.get(d, 0.0) + pnl
    trading_day_pnls = list(daily_pnl_map.values())
    trading_day_pnls_arr = np.array(trading_day_pnls) if trading_day_pnls else np.array([])

    # Trading-days-only Sharpe (legacy comparison)
    if len(trading_day_pnls_arr) >= 2 and np.std(trading_day_pnls_arr, ddof=1) > 0:
        sharpe_tdo = float(
            np.mean(trading_day_pnls_arr) / np.std(trading_day_pnls_arr, ddof=1) * np.sqrt(252)
        )
    else:
        sharpe_tdo = 0.0

    # Dollar-PnL Sharpe (legacy comparison)
    sharpe_dollar = sharpe_tdo  # same when using dollar PnL

    n_trading_days = len(daily_pnl_map)

    return MetricsSummary(
        n_trades=len(trade_pnls),
        n_trading_days=n_trading_days,
        n_calendar_days=len(all_dates),
        total_pnl=sum(trade_pnls),
        sharpe=annualized_sharpe(daily_ret),
        sortino=annualized_sortino(daily_ret),
        max_drawdown_pct=max_drawdown_pct(eq_curve),
        hit_rate=hit_rate(trade_pnls),
        profit_factor=profit_factor(trade_pnls),
        avg_win=avg_win(trade_pnls),
        avg_loss=avg_loss(trade_pnls),
        ev_per_trade=ev_per_trade(trade_pnls),
        final_equity=float(eq_curve[-1]) if len(eq_curve) > 0 else bankroll,
        sharpe_trading_days_only=sharpe_tdo,
        sharpe_dollar_pnl=sharpe_dollar,
    )
