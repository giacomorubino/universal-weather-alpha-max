"""Core position data models — immutable snapshots, state machine, lifecycle events.

Schema version: 1.0.0

Design:
  EntrySnapshot — frozen record of everything known at entry time.
  RevaluationSnapshot — current valuation computed at any recheck.
  PositionDecision — the output of the policy engine per position per recheck.
  PositionLifecycleEvent — auditable state transition record.

All models are serializable to/from dict for JSONL persistence.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field, asdict
from datetime import date, datetime
from enum import Enum
from typing import Any


SCHEMA_VERSION = "1.0.0"


# ── Enums ──


class PositionState(str, Enum):
    """Position lifecycle states."""
    OPEN_FRESH = "OPEN_FRESH"           # Just entered, no revaluation yet
    OPEN_VALIDATED = "OPEN_VALIDATED"     # Revalued and confirmed still good
    OPEN_WEAKENED = "OPEN_WEAKENED"       # Revalued, edge deteriorated but positive
    OPEN_STALE = "OPEN_STALE"            # Supporting data is stale
    REDUCE_SIGNALLED = "REDUCE_SIGNALLED" # Policy says reduce
    EXIT_SIGNALLED = "EXIT_SIGNALLED"     # Policy says exit
    HEDGE_SIGNALLED = "HEDGE_SIGNALLED"   # Research only
    CLOSED = "CLOSED"                     # Position exited (by management or settlement)


class PositionAction(str, Enum):
    """Actions the policy engine can output."""
    HOLD = "HOLD"
    REDUCE = "REDUCE"
    EXIT = "EXIT"
    HEDGE = "HEDGE"             # Research flag only
    DO_NOT_REENTER = "DO_NOT_REENTER"


class PositionCategory(str, Enum):
    """Whether the position targets today or a future date."""
    SAME_DAY = "same_day"       # Settlement today
    NEXT_DAY = "next_day"       # Settlement tomorrow or later


class WindowSource(str, Enum):
    """Which trading window originated this position."""
    PRIMARY_PM = "primary_pm"   # 5:50-6:30 PM ET, 12z ECMWF, targets tomorrow
    SECONDARY_AM = "secondary_am"  # 4:30-5:30 AM ET, 00z ECMWF, targets today


class StalenessClass(str, Enum):
    """Data freshness classification."""
    FRESH = "FRESH"
    AGING = "AGING"
    STALE = "STALE"
    UNTRUSTWORTHY = "UNTRUSTWORTHY"


# ── Entry Snapshot ──


@dataclass(frozen=True)
class EntrySnapshot:
    """Immutable record of everything known at position entry.

    Contains enough information to:
      - replay management decisions later
      - reconcile whether exits were correct
      - attribute management gains/losses
    """
    # Identity
    position_id: str                    # UUID
    schema_version: str = SCHEMA_VERSION

    # Instrument
    ticker: str = ""
    city: str = ""
    event_date: str = ""                # ISO date of settlement
    side: str = "no"                    # always "no" for v1
    market_type: str = "B"              # always "B" for v1

    # Bracket geometry
    threshold_low: float = 0.0
    threshold_high: float = 0.0

    # Entry timing
    entry_ts_utc: str = ""              # ISO datetime
    entry_cycle_id: str = ""
    window_source: str = ""             # WindowSource value
    position_category: str = ""         # PositionCategory value

    # Entry quote
    entry_yes_bid: int | None = None    # cents
    entry_yes_ask: int | None = None    # cents
    entry_no_bid: int | None = None     # cents
    entry_no_ask: int | None = None     # cents
    entry_spread_cents: int | None = None
    entry_price_source: str = ""

    # Entry size
    entry_count: int = 0                # number of NO contracts
    entry_limit_price_cents: int = 0    # NO price we paid (cents)
    entry_cost_dollars: float = 0.0     # count * price / 100
    entry_fee_dollars: float = 0.0

    # Entry score / features
    entry_score: float = 0.0            # frac_in
    entry_score_name: str = "frac_in"
    entry_frac_in: float = 0.0
    entry_frac_above: float = 0.0
    entry_frac_below: float = 0.0
    entry_ens_mean: float = 0.0
    entry_ens_std: float = 0.0
    entry_n_members: int = 0

    # Entry EV estimate
    entry_no_price: float = 0.0         # 0-1 scale
    entry_yes_price: float = 0.0        # 0-1 scale
    # entry_ev_net is: P(NO_wins) - no_price - fees_per_contract
    # We don't have calibrated P(NO) at entry, so this is stored as
    # the raw edge proxy: (1 - yes_price) - no_price = 0 for fair contracts
    # Real EV requires calibration; we store the components instead.

    # Strategy provenance
    strategy_name: str = "daemon_frac_in_v3"
    strategy_version: str = "1.0.0"
    deployment_mode: str = ""

    # Forecast metadata
    forecast_source: str = "open_meteo_ecmwf_ifs025"
    forecast_vintage: str = ""          # "12z" or "00z"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> EntrySnapshot:
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    @staticmethod
    def create_id() -> str:
        return str(uuid.uuid4())


# ── Revaluation Snapshot ──


@dataclass
class RevaluationSnapshot:
    """Current valuation of a held position at recheck time.

    Computed fresh at each revaluation cycle. Not immutable because
    we accumulate observation data incrementally.
    """
    # Link to position
    position_id: str = ""
    ticker: str = ""
    reval_ts_utc: str = ""              # ISO datetime
    reval_cycle_id: str = ""

    # Current quote
    current_yes_bid: int | None = None  # cents
    current_yes_ask: int | None = None  # cents
    current_no_bid: int | None = None   # cents
    current_no_ask: int | None = None   # cents
    current_spread_cents: int | None = None
    quote_age_seconds: float = 0.0

    # Current geometry (from fresh ensemble if available)
    current_frac_in: float | None = None
    current_frac_above: float | None = None
    current_frac_below: float | None = None
    current_ens_mean: float | None = None
    current_ens_std: float | None = None
    current_n_members: int | None = None
    current_score: float | None = None

    # Forecast freshness
    forecast_age_hours: float | None = None
    forecast_vintage: str = ""          # "12z" or "00z"

    # Observation data (same-day only)
    current_temp_f: float | None = None
    running_max_f: float | None = None
    observation_ts_utc: str = ""
    temp_trend_slope: float | None = None  # °F/hour over last 2-3 hours
    hours_remaining: float | None = None   # until settlement window closes

    # Derived: position-relative metrics
    time_to_settlement_hours: float | None = None

    # Current EV estimate
    # For a NO position: EV = P(NO_wins) - executable_no_price - fees
    # executable_no_price for exit = no_bid (we'd sell at bid)
    # For hold valuation: we use current no_ask as replacement cost
    current_executable_no_bid: float | None = None   # 0-1 scale, what we'd get if we sold
    current_executable_no_ask: float | None = None   # 0-1 scale, what a new entry would cost

    # Edge deterioration from entry
    edge_deterioration_abs: float | None = None   # EV_now - EV_entry (negative = worse)
    edge_deterioration_pct: float | None = None   # (EV_now / EV_entry) - 1

    # Rank in current universe
    current_rank: int | None = None     # rank in fresh scoring of all candidates
    universe_size: int | None = None    # total scored candidates

    # Staleness
    forecast_staleness: str = ""        # StalenessClass value
    observation_staleness: str = ""     # StalenessClass value
    quote_staleness: str = ""           # StalenessClass value
    overall_staleness: str = ""         # StalenessClass value

    # Observation-based danger (same-day)
    observation_danger_score: float | None = None  # 0-1, higher = more danger
    observation_contradiction: bool = False

    # Quality flags
    has_fresh_forecast: bool = False
    has_fresh_observation: bool = False
    has_fresh_quote: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RevaluationSnapshot:
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


# ── Policy Decision ──


@dataclass
class PositionDecision:
    """Output of the policy engine for one position at one recheck."""
    position_id: str = ""
    ticker: str = ""
    decision_ts_utc: str = ""
    decision_cycle_id: str = ""

    # Action
    action: str = ""                    # PositionAction value
    new_state: str = ""                 # PositionState value

    # Reasons (ordered by priority)
    reasons: list[str] = field(default_factory=list)
    primary_trigger: str = ""           # which rule fired first

    # Reduce details (if action == REDUCE)
    reduce_target_count: int | None = None  # how many contracts to keep
    reduce_qty: int | None = None           # how many to sell

    # Snapshot references
    entry_snapshot_id: str = ""
    reval_snapshot_id: str = ""

    # Key metrics at decision time
    entry_ev_proxy: float | None = None
    current_ev_proxy: float | None = None
    deterioration_abs: float | None = None
    staleness_class: str = ""
    danger_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PositionDecision:
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


# ── Lifecycle Event ──


@dataclass
class PositionLifecycleEvent:
    """Auditable state transition record."""
    event_id: str = ""
    position_id: str = ""
    ticker: str = ""
    event_ts_utc: str = ""

    # Transition
    from_state: str = ""
    to_state: str = ""
    trigger: str = ""                   # what caused the transition
    action: str = ""                    # PositionAction that was taken

    # Context
    cycle_id: str = ""
    window_name: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PositionLifecycleEvent:
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    @staticmethod
    def create_id() -> str:
        return str(uuid.uuid4())[:12]
