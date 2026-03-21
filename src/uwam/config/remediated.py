"""Remediated strategy configuration — statistically honest.

Changes from legacy strategy.py:
  1. REMOVED: Data-mined city blacklist (was chosen on full-sample PnL)
  2. REMOVED: Optimized top_k=5 (was selected by cascading parameter sweep)
  3. FIXED: Sizing mode matches between replay and live (fixed_notional for v1)
  4. FIXED: Risk limits are finite and enforced
  5. FIXED: Kelly hit rates removed (were hardcoded from full-sample data)

All parameters are either:
  - Fixed ex-ante (before seeing any data): contract types, side, price filters
  - Literature-motivated: Kelly fraction, risk limits
  - Conservatively chosen: top_k=10 (default, not optimized)
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class DeploymentMode(str, Enum):
    REPLAY = "replay"
    SHADOW = "shadow"
    MICRO_LIVE = "micro_live"
    LIVE = "live"


class ReplayMode(str, Enum):
    """Replay execution assumptions."""
    OPTIMISTIC = "optimistic"   # midpoint fill, min slippage
    BASE = "base"               # ask-side fill, base slippage
    STRICT = "strict"           # ask-side fill, conservative slippage, depth cap
    CONSERVATIVE = "conservative"  # worst reasonable assumptions


@dataclass(frozen=True)
class ReplayAssumptions:
    """Explicit execution assumptions for each replay mode."""
    mode: ReplayMode
    fill_price_rule: str        # "midpoint" | "ask_side" | "ask_plus_slippage"
    slippage_cents: float       # fixed slippage per contract in cents
    max_contracts_per_order: int  # depth cap
    require_quoted: bool        # reject unquoted contracts
    min_trades_before_snapshot: int  # minimum trades for price validity

    @classmethod
    def optimistic(cls) -> "ReplayAssumptions":
        return cls(
            mode=ReplayMode.OPTIMISTIC,
            fill_price_rule="midpoint",
            slippage_cents=0.0,
            max_contracts_per_order=100,
            require_quoted=True,
            min_trades_before_snapshot=1,
        )

    @classmethod
    def base(cls) -> "ReplayAssumptions":
        return cls(
            mode=ReplayMode.BASE,
            fill_price_rule="ask_side",
            slippage_cents=0.5,
            max_contracts_per_order=50,
            require_quoted=True,
            min_trades_before_snapshot=2,
        )

    @classmethod
    def strict(cls) -> "ReplayAssumptions":
        return cls(
            mode=ReplayMode.STRICT,
            fill_price_rule="ask_plus_slippage",
            slippage_cents=1.0,
            max_contracts_per_order=25,
            require_quoted=True,
            min_trades_before_snapshot=3,
        )

    @classmethod
    def conservative(cls) -> "ReplayAssumptions":
        return cls(
            mode=ReplayMode.CONSERVATIVE,
            fill_price_rule="ask_plus_slippage",
            slippage_cents=2.0,
            max_contracts_per_order=15,
            require_quoted=True,
            min_trades_before_snapshot=5,
        )


@dataclass
class RemediatedConfig:
    """Remediated production spec — statistically honest parameters.

    Every parameter is either:
      - Fixed ex-ante (before any backtesting)
      - Literature-motivated
      - Conservatively chosen (not optimized)
    """
    # ── Identity ──
    strategy_name: str = "frac_in_v3_remediated"
    strategy_version: str = "3.0.0"
    mode: DeploymentMode = DeploymentMode.SHADOW

    # ── Universe (fixed ex-ante) ──
    side: str = "NO"
    contract_types: list[str] | None = None  # defaults to ["B"]
    same_day_eligible: bool = False
    require_quoted: bool = True
    min_yes_price: float = 0.03     # 3c floor (ex-ante, covers fee floor)
    max_yes_price: float = 0.90     # 90c ceiling (ex-ante)

    # ── City filter: NONE (remediation: removed data-mined blacklist) ──
    city_whitelist: list[str] | None = None   # empty = all cities
    city_blacklist: list[str] | None = None   # empty = no exclusions

    # ── Score (zero-parameter) ──
    score_name: str = "frac_in"
    score_direction: str = "higher_is_better"
    top_k: int = 10                 # NOT optimized; conservative default
    min_score_threshold: float = 0.0

    # ── Sizing: fixed notional (v1 remediation) ──
    # Kelly with hardcoded hit rates is REMOVED.
    # Fixed notional is simpler, doesn't require estimated probabilities,
    # and ensures replay matches live exactly.
    bankroll: float = 1000.0
    sizing_mode: str = "fixed_notional"
    fixed_notional: float = 25.0    # $25 per trade
    max_position_per_trade: float = 200.0
    max_daily_notional: float = 500.0
    max_city_notional: float = 200.0
    max_concurrent_positions: int = 50

    # ── Execution ──
    execution_mode: str = "aggressive_no_at_ask"
    stale_quote_max_age_seconds: float = 60.0
    max_spread_cents: int = 10
    require_two_sided_book: bool = True

    # ── Risk (FINITE limits — enforced) ──
    daily_loss_limit: float = 100.0    # stop after $100 daily loss
    kill_switch_drawdown_pct: float = 25.0  # kill at 25% peak drawdown
    forecast_parity_veto: bool = True
    data_freshness_veto: bool = True

    # ── Forecast ──
    ensemble_source: str = "open_meteo_ecmwf_ifs025"
    ensemble_run_vintage: str = "D-1_latest"
    member_tmax_method: str = "quadratic_interpolated"
    n_expected_members: int = 51
    min_valid_members: int = 30

    # ── Kalshi fees ──
    kalshi_fee_rate: float = 0.07

    def __post_init__(self):
        if self.contract_types is None:
            self.contract_types = ["B"]
        if self.city_blacklist is None:
            self.city_blacklist = []
        if self.city_whitelist is None:
            self.city_whitelist = []
