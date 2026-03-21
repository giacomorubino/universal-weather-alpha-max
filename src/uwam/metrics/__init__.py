"""Canonical metrics module — statistically honest performance measurement."""
from uwam.metrics.core import (
    compute_daily_returns,
    annualized_sharpe,
    annualized_sortino,
    max_drawdown_pct,
    hit_rate,
    profit_factor,
    avg_win,
    avg_loss,
    ev_per_trade,
    MetricsSummary,
    compute_metrics_summary,
)
