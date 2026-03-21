"""Locked strategy configuration for frac_in V3.

Optimized via parameter sweep on 60/40 train/test split (Apr 2024 - Mar 2026).
OOS/IS Sharpe ratio: 0.99 (no decay). All parameters are empirically justified.

STRATEGY RULES:
  1. Every evening at 8-9pm ET, scan all bracket contracts for tomorrow
  2. Score each by frac_in (fraction of ensemble members inside bracket)
  3. Rank descending, take top 5
  4. Size each via quarter-Kelly: f = 0.25 * (hit*b - q) / b
     where b = yes_price/no_price, hit = empirical bucket hit rate
  5. Buy NO aggressively at the ask
  6. Repeat daily
"""
from __future__ import annotations

from enum import Enum
from pydantic import BaseModel


class DeploymentMode(str, Enum):
    REPLAY = "replay"
    SHADOW = "shadow"
    MICRO_LIVE = "micro_live"
    LIVE = "live"


class StrategyConfig(BaseModel):
    """Locked production spec — frac_in V3, optimized parameters."""

    # ── Identity ──
    strategy_name: str = "frac_in_v3"
    strategy_version: str = "2.1.0"       # v2.1: quarter-Kelly sizing
    mode: DeploymentMode = DeploymentMode.SHADOW

    # ── Universe ──
    side: str = "NO"
    contract_types: list[str] = ["B"]      # brackets only
    same_day_eligible: bool = False        # next-day only
    require_quoted: bool = True            # real bid/ask required
    min_yes_price: float = 0.03            # 3c floor
    max_yes_price: float = 0.90            # 90c ceiling

    # ── City blacklist (negative PnL in replay) ──
    city_whitelist: list[str] = []         # empty = all cities
    city_blacklist: list[str] = [
        "Seattle",      # -$1,183  68% hit — consistently worst
        "Boston",       # -$749    61% hit
        "Las Vegas",    # -$519    57% hit
        "Dallas",       # worst at optimal top-5 config
    ]

    # ── Score ──
    score_name: str = "frac_in"
    score_direction: str = "higher_is_better"
    top_k: int = 5                         # OPTIMIZED: 5 >> 10 (Sharpe 3.27 vs 2.12)
    min_score_threshold: float = 0.0       # ranking handles filtering

    # ── Sizing: quarter-Kelly, compounding ──
    bankroll: float = 1000.0
    sizing_mode: str = "kelly"
    kelly_fraction: float = 0.25           # quarter-Kelly (Sharpe 3.34, $27K PnL)
    max_kelly_pct: float = 0.05            # cap at 5% of equity per trade
    max_position_per_trade: float = 200.0
    max_daily_notional: float = float("inf")
    max_city_notional: float = float("inf")
    max_concurrent_positions: int = 100

    # ── Execution ──
    execution_mode: str = "aggressive_no_at_ask"
    stale_quote_max_age_seconds: float = 60.0
    max_spread_cents: int = 10
    require_two_sided_book: bool = True

    # ── Risk ──
    daily_loss_limit: float = float("inf")
    kill_switch_drawdown_pct: float = float("inf")
    forecast_parity_veto: bool = True
    data_freshness_veto: bool = True

    # ── Forecast ──
    ensemble_source: str = "open_meteo_ecmwf_ifs025"
    ensemble_run_vintage: str = "D-1_latest"
    member_tmax_method: str = "quadratic_interpolated"  # V3
    n_expected_members: int = 51
    min_valid_members: int = 30

    # ── Kalshi fees ──
    kalshi_fee_rate: float = 0.07
    slippage_bp: float = 1.0
