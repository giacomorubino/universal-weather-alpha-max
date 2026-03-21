"""Post-order verification — confirm what actually happened on the exchange.

After every order submission, verify:
  1. Exchange acknowledged (returned order_id)
  2. Fill quantity matches request
  3. Fill price within expected bounds
  4. No duplicate position for same ticker in this cycle
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo

from uwam.execution.order_intent import OrderIntent
from uwam.execution.order_state import OrderRecord, OrderStatus

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VerificationResult:
    """Result of post-order verification."""
    intent_id: str
    exchange_order_id: str | None
    verified_ts_utc: datetime
    ack_confirmed: bool
    fill_qty_matches: bool
    fill_price_reasonable: bool
    no_duplicate_position: bool
    all_verified: bool
    warnings: list[str] = field(default_factory=list)


class OrderVerifier:
    """Verifies orders after submission."""

    def __init__(self, client=None):
        self.client = client

    def verify(
        self,
        intent: OrderIntent,
        record: OrderRecord,
        cycle_filled_tickers: set[str],
    ) -> VerificationResult:
        now = datetime.now(ZoneInfo("UTC"))
        warnings = []

        # 1. Ack confirmed
        ack = record.exchange_order_id is not None

        # 2. Fill qty
        fill_match = record.fill_count == intent.target_count
        if record.fill_count > 0 and record.fill_count < intent.target_count:
            warnings.append(f"partial_fill:{record.fill_count}/{intent.target_count}")
            fill_match = True  # partial is acceptable for V1

        # 3. Fill price reasonable (within 2c of limit)
        price_ok = True
        if record.fill_price_cents is not None:
            if record.fill_price_cents > intent.limit_price_cents + 2:
                price_ok = False
                warnings.append(f"fill_price_too_high:{record.fill_price_cents}c > limit+2c")
            elif record.fill_price_cents < intent.limit_price_cents:
                warnings.append(f"price_improvement:{intent.limit_price_cents - record.fill_price_cents}c")

        # 4. No duplicate
        no_dup = record.ticker not in cycle_filled_tickers

        all_ok = ack and fill_match and price_ok and no_dup

        return VerificationResult(
            intent_id=intent.intent_id,
            exchange_order_id=record.exchange_order_id,
            verified_ts_utc=now,
            ack_confirmed=ack,
            fill_qty_matches=fill_match,
            fill_price_reasonable=price_ok,
            no_duplicate_position=no_dup,
            all_verified=all_ok,
            warnings=warnings,
        )
