"""Order sizing — fixed notional or proportional.

REMEDIATED: Kelly with full-sample hit rates has been removed.
The hardcoded hit rates (97%, 90%, etc.) were estimated on the full sample,
which is a form of lookahead bias. They are preserved below only for reference.

Production v3 uses fixed_notional sizing: $25 per trade, regardless of price.
This matches the replay exactly and requires no estimated probabilities.
"""
from __future__ import annotations

import math
from typing import Any


def compute_order_size(
    no_price: float,
    config: Any,
    current_equity: float | None = None,
    frac_in: float = 0.0,
    daily_notional_used: float = 0.0,
    city_notional_used: float = 0.0,
) -> int:
    """Compute number of NO contracts.

    Sizing modes:
      - fixed_notional: alloc = config.fixed_notional (default $25)
      - proportional: alloc = equity * allocation_pct / 100
      - kelly: DEPRECATED (uses full-sample hit rates)
    """
    if no_price <= 0.01 or no_price >= 0.99:
        return 0

    equity = current_equity if current_equity is not None else config.bankroll
    if equity <= 0:
        return 0

    sizing_mode = getattr(config, "sizing_mode", "fixed_notional")

    if sizing_mode == "fixed_notional":
        alloc = getattr(config, "fixed_notional", 25.0)
    elif sizing_mode == "kelly":
        # DEPRECATED: kept for backward compatibility with legacy StrategyConfig
        yes_price = 1.0 - no_price
        p = _estimate_hit_rate_deprecated(no_price)
        q = 1.0 - p
        b = yes_price / no_price
        kelly_f = (p * b - q) / b
        if kelly_f <= 0:
            return 0
        kelly_fraction = getattr(config, "kelly_fraction", 0.25)
        max_kelly_pct = getattr(config, "max_kelly_pct", 0.05)
        actual_f = min(kelly_fraction * kelly_f, max_kelly_pct)
        alloc = equity * actual_f
    else:
        # Proportional
        alloc_pct = getattr(config, "allocation_pct", 2.0)
        alloc = equity * (alloc_pct / 100.0)

    alloc = min(alloc, config.max_position_per_trade)

    n_contracts = int(alloc / no_price)
    return max(0, n_contracts)


def _estimate_hit_rate_deprecated(no_price: float) -> float:
    """DEPRECATED: Full-sample hit rates. Do not use in production."""
    _HIT_RATES = [
        (0.90, 1.00, 0.97), (0.80, 0.90, 0.90), (0.70, 0.80, 0.80),
        (0.60, 0.70, 0.68), (0.50, 0.60, 0.60), (0.00, 0.50, 0.55),
    ]
    for lo, hi, rate in _HIT_RATES:
        if lo <= no_price < hi:
            return rate
    return 0.55


def kalshi_fee(n_contracts: int, yes_price_cents: int, fee_rate: float = 0.07) -> float:
    """Exact Kalshi fee: ceil(rate * n * P * (1-P) * 100) / 100 in dollars."""
    p = yes_price_cents / 100.0
    raw = fee_rate * n_contracts * p * (1 - p)
    return math.ceil(raw * 100) / 100
