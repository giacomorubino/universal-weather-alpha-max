"""Order state machine — tracks every order through its lifecycle.

States:
    CREATED → SUBMITTED → FILLED | REJECTED | FAILED
    CREATED → CANCELLED (pre-submission safety failure)
    CREATED → FAILED (infrastructure error before submission)
    Any non-terminal → FAILED (unexpected error)
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from zoneinfo import ZoneInfo


class OrderStatus(str, Enum):
    CREATED = "CREATED"
    SUBMITTED = "SUBMITTED"
    FILLED = "FILLED"
    REJECTED = "REJECTED"
    CANCELLED = "CANCELLED"
    FAILED = "FAILED"


TERMINAL_STATES = frozenset({
    OrderStatus.FILLED,
    OrderStatus.REJECTED,
    OrderStatus.CANCELLED,
    OrderStatus.FAILED,
})

_VALID_TRANSITIONS: dict[OrderStatus, set[OrderStatus]] = {
    OrderStatus.CREATED:   {OrderStatus.SUBMITTED, OrderStatus.CANCELLED, OrderStatus.FAILED},
    OrderStatus.SUBMITTED: {OrderStatus.FILLED, OrderStatus.REJECTED, OrderStatus.FAILED},
    OrderStatus.FILLED:    set(),
    OrderStatus.REJECTED:  set(),
    OrderStatus.CANCELLED: set(),
    OrderStatus.FAILED:    set(),
}


@dataclass
class OrderRecord:
    """Mutable order record — tracks one order through its lifecycle."""
    order_record_id: str
    intent_id: str
    cycle_id: str
    client_order_id: str
    exchange_order_id: str | None = None

    ticker: str = ""
    city: str = ""
    side: str = "no"
    action: str = "buy"
    submitted_count: int = 0
    limit_price_cents: int = 0

    status: OrderStatus = OrderStatus.CREATED
    created_ts_utc: datetime = field(default_factory=lambda: datetime.now(ZoneInfo("UTC")))
    submitted_ts_utc: datetime | None = None
    terminal_ts_utc: datetime | None = None

    fill_count: int = 0
    fill_price_cents: int | None = None
    rejection_reason: str | None = None
    error_message: str | None = None

    transitions: list[dict] = field(default_factory=list)

    @staticmethod
    def from_intent(intent) -> OrderRecord:
        """Create an OrderRecord from an OrderIntent."""
        return OrderRecord(
            order_record_id=str(uuid.uuid4()),
            intent_id=intent.intent_id,
            cycle_id=intent.cycle_id,
            client_order_id=str(uuid.uuid4()),
            ticker=intent.ticker,
            city=intent.city,
            side=intent.side,
            action=intent.action,
            submitted_count=intent.target_count,
            limit_price_cents=intent.limit_price_cents,
        )


class OrderStateMachine:
    """Manages state transitions for one order."""

    def __init__(self, record: OrderRecord):
        self.record = record

    @property
    def is_terminal(self) -> bool:
        return self.record.status in TERMINAL_STATES

    def _transition(self, new_status: OrderStatus, reason: str = "") -> None:
        old = self.record.status
        if old in TERMINAL_STATES:
            # Already terminal — ignore further transitions
            return
        if new_status not in _VALID_TRANSITIONS.get(old, set()):
            new_status = OrderStatus.FAILED
            reason = f"invalid_transition:{old.value}->{new_status.value}: {reason}"

        now = datetime.now(ZoneInfo("UTC"))
        self.record.transitions.append({
            "ts": now.isoformat(),
            "from": old.value,
            "to": new_status.value,
            "reason": reason,
        })
        self.record.status = new_status
        if new_status in TERMINAL_STATES:
            self.record.terminal_ts_utc = now

    def mark_submitted(self, exchange_order_id: str | None = None) -> None:
        self.record.submitted_ts_utc = datetime.now(ZoneInfo("UTC"))
        self.record.exchange_order_id = exchange_order_id
        self._transition(OrderStatus.SUBMITTED, "api_call_succeeded")

    def mark_filled(self, fill_count: int, fill_price_cents: int | None = None) -> None:
        self.record.fill_count = fill_count
        self.record.fill_price_cents = fill_price_cents
        self._transition(OrderStatus.FILLED, f"filled:{fill_count}")

    def mark_rejected(self, reason: str) -> None:
        self.record.rejection_reason = reason
        self._transition(OrderStatus.REJECTED, reason)

    def mark_cancelled(self, reason: str) -> None:
        self._transition(OrderStatus.CANCELLED, reason)

    def mark_failed(self, error: str) -> None:
        self.record.error_message = error
        self._transition(OrderStatus.FAILED, error)
