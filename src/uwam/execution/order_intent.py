"""Order intent — the strategy's execution intention before submission.

An OrderIntent captures everything needed to decide whether and how to
submit an order. Immutable after creation.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo


@dataclass(frozen=True)
class QuoteSnapshot:
    """Orderbook snapshot at the moment the intent was created."""
    ticker: str
    snapshot_ts_utc: datetime
    yes_bid: int | None       # cents, from orderbook
    yes_ask: int | None       # cents
    no_bid: int | None        # derived: 100 - yes_ask
    no_ask: int | None        # derived: 100 - yes_bid
    spread_cents: int | None  # no_ask - no_bid
    price_source: str         # "orderbook", "last_price", etc.

    @property
    def is_two_sided(self) -> bool:
        return self.yes_bid is not None and self.yes_ask is not None

    def is_stale(self, max_age_seconds: float = 60.0) -> bool:
        age = (datetime.now(ZoneInfo("UTC")) - self.snapshot_ts_utc).total_seconds()
        return age > max_age_seconds

    @property
    def quote_age_seconds(self) -> float:
        return (datetime.now(ZoneInfo("UTC")) - self.snapshot_ts_utc).total_seconds()


@dataclass(frozen=True)
class ScoreSnapshot:
    """Frozen copy of scoring state at intent creation time."""
    score: float
    score_name: str
    frac_in: float
    frac_above: float
    frac_below: float
    ens_mean: float
    ens_std: float
    n_members: int


@dataclass(frozen=True)
class OrderIntent:
    """The strategy's intention to place one order."""
    intent_id: str
    created_ts_utc: datetime
    cycle_id: str

    # What to trade
    ticker: str
    city: str
    event_date: str       # ISO date
    side: str             # always "no" for V1
    action: str           # always "buy" for V1

    # How much
    target_count: int
    limit_price_cents: int    # NO price in cents (aggressive at ask)
    max_cost_cents: int       # target_count * limit_price_cents
    estimated_fee_dollars: float

    # Snapshots
    quote: QuoteSnapshot
    score: ScoreSnapshot

    # Provenance
    strategy_name: str
    strategy_version: str
    deployment_mode: str

    @staticmethod
    def create(
        cycle_id: str,
        ticker: str,
        city: str,
        event_date: str,
        target_count: int,
        limit_price_cents: int,
        estimated_fee_dollars: float,
        quote: QuoteSnapshot,
        score: ScoreSnapshot,
        strategy_name: str,
        strategy_version: str,
        deployment_mode: str,
    ) -> OrderIntent:
        """Factory with auto-generated ID and timestamp."""
        return OrderIntent(
            intent_id=str(uuid.uuid4()),
            created_ts_utc=datetime.now(ZoneInfo("UTC")),
            cycle_id=cycle_id,
            ticker=ticker,
            city=city,
            event_date=event_date,
            side="no",
            action="buy",
            target_count=target_count,
            limit_price_cents=limit_price_cents,
            max_cost_cents=target_count * limit_price_cents,
            estimated_fee_dollars=estimated_fee_dollars,
            quote=quote,
            score=score,
            strategy_name=strategy_name,
            strategy_version=strategy_version,
            deployment_mode=deployment_mode,
        )
