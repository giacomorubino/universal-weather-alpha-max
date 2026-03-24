"""Position store — persistent, indexed storage for active positions.

Stores positions as JSONL with in-memory index for fast lookup.
Supports both shadow and live modes.

Storage layout:
  data/positions/positions.jsonl    — entry snapshots (append-only)
  data/positions/revaluations.jsonl — revaluation snapshots (append-only)
  data/positions/decisions.jsonl    — policy decisions (append-only)
  data/positions/events.jsonl       — lifecycle events (append-only)
  data/positions/active.json        — current active position state (overwritten)
"""
from __future__ import annotations

import json
import logging
from datetime import date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from dataclasses import dataclass, field, asdict

from uwam.positions.models import (
    EntrySnapshot,
    RevaluationSnapshot,
    PositionDecision,
    PositionLifecycleEvent,
    PositionState,
    PositionCategory,
)

logger = logging.getLogger(__name__)


@dataclass
class ActivePosition:
    """In-memory representation of a live position."""
    entry: EntrySnapshot
    state: PositionState
    current_count: int          # may be reduced from entry_count
    last_reval: RevaluationSnapshot | None = None
    last_decision: PositionDecision | None = None


class PositionStore:
    """Persistent position store with in-memory index.

    Thread-safe: no (daemon is single-threaded).
    """

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)

        self._positions_file = data_dir / "positions.jsonl"
        self._revals_file = data_dir / "revaluations.jsonl"
        self._decisions_file = data_dir / "decisions.jsonl"
        self._events_file = data_dir / "events.jsonl"
        self._active_file = data_dir / "active.json"

        # In-memory index: position_id → ActivePosition
        self._active: dict[str, ActivePosition] = {}
        # Ticker → position_id for quick lookup
        self._ticker_index: dict[str, str] = {}

        self._load_active()

    def _load_active(self) -> None:
        """Load active positions from state file."""
        if not self._active_file.exists():
            return
        try:
            with open(self._active_file) as f:
                data = json.load(f)
            for pid, pdata in data.items():
                entry = EntrySnapshot.from_dict(pdata["entry"])
                state = PositionState(pdata["state"])
                count = pdata.get("current_count", entry.entry_count)
                ap = ActivePosition(
                    entry=entry,
                    state=state,
                    current_count=count,
                )
                self._active[pid] = ap
                self._ticker_index[entry.ticker] = pid
            logger.info("Loaded %d active positions", len(self._active))
        except Exception as e:
            logger.warning("Failed to load active positions: %s", e)

    def _save_active(self) -> None:
        """Atomically save active position state."""
        data = {}
        for pid, ap in self._active.items():
            data[pid] = {
                "entry": ap.entry.to_dict(),
                "state": ap.state.value,
                "current_count": ap.current_count,
            }
        tmp = self._active_file.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2, default=str)
        tmp.replace(self._active_file)

    def _append_jsonl(self, path: Path, record: dict[str, Any]) -> None:
        """Append a record to a JSONL file."""
        with open(path, "a") as f:
            f.write(json.dumps(record, default=str) + "\n")

    # ── Entry ──

    def record_entry(self, entry: EntrySnapshot) -> None:
        """Record a new position entry."""
        ap = ActivePosition(
            entry=entry,
            state=PositionState.OPEN_FRESH,
            current_count=entry.entry_count,
        )
        self._active[entry.position_id] = ap
        self._ticker_index[entry.ticker] = entry.position_id

        self._append_jsonl(self._positions_file, entry.to_dict())
        self._save_active()

        logger.info("Position OPENED: %s | %s | %d NO @%dc | frac_in=%.3f",
                     entry.position_id[:8], entry.ticker,
                     entry.entry_count, entry.entry_limit_price_cents,
                     entry.entry_frac_in)

    # ── Revaluation ──

    def record_revaluation(self, reval: RevaluationSnapshot) -> None:
        """Record a revaluation snapshot for an active position."""
        self._append_jsonl(self._revals_file, reval.to_dict())

        ap = self._active.get(reval.position_id)
        if ap:
            ap.last_reval = reval

    # ── Decision ──

    def record_decision(self, decision: PositionDecision) -> None:
        """Record a policy decision and update position state."""
        self._append_jsonl(self._decisions_file, decision.to_dict())

        ap = self._active.get(decision.position_id)
        if ap:
            old_state = ap.state
            new_state = PositionState(decision.new_state)
            ap.state = new_state
            ap.last_decision = decision

            # Handle reductions
            if decision.reduce_qty is not None and decision.reduce_qty > 0:
                ap.current_count = max(0, ap.current_count - decision.reduce_qty)

            self._save_active()

            logger.info("Decision: %s | %s → %s | action=%s | reasons=%s",
                         decision.ticker, old_state.value, new_state.value,
                         decision.action, decision.primary_trigger)

    # ── Lifecycle Events ──

    def record_event(self, event: PositionLifecycleEvent) -> None:
        """Record an auditable lifecycle event."""
        self._append_jsonl(self._events_file, event.to_dict())

    # ── Close ──

    def close_position(self, position_id: str, reason: str = "settlement") -> None:
        """Mark a position as closed and remove from active set."""
        ap = self._active.get(position_id)
        if ap:
            ap.state = PositionState.CLOSED
            event = PositionLifecycleEvent(
                event_id=PositionLifecycleEvent.create_id(),
                position_id=position_id,
                ticker=ap.entry.ticker,
                event_ts_utc=datetime.now(ZoneInfo("UTC")).isoformat(),
                from_state=ap.state.value,
                to_state=PositionState.CLOSED.value,
                trigger=reason,
            )
            self.record_event(event)

            # Remove from active
            del self._active[position_id]
            self._ticker_index.pop(ap.entry.ticker, None)
            self._save_active()

            logger.info("Position CLOSED: %s | %s | reason=%s",
                         position_id[:8], ap.entry.ticker, reason)

    # ── Queries ──

    def get_active_positions(self) -> list[ActivePosition]:
        """Return all active (non-closed) positions."""
        return list(self._active.values())

    def get_position_by_ticker(self, ticker: str) -> ActivePosition | None:
        """Look up an active position by ticker."""
        pid = self._ticker_index.get(ticker)
        if pid:
            return self._active.get(pid)
        return None

    def get_position_by_id(self, position_id: str) -> ActivePosition | None:
        """Look up an active position by ID."""
        return self._active.get(position_id)

    def get_held_tickers(self) -> set[str]:
        """Return set of all actively held tickers."""
        return set(self._ticker_index.keys())

    def get_same_day_positions(self, today: date) -> list[ActivePosition]:
        """Return positions whose settlement date is today."""
        today_str = today.isoformat()
        return [
            ap for ap in self._active.values()
            if ap.entry.event_date == today_str
        ]

    def get_next_day_positions(self, today: date) -> list[ActivePosition]:
        """Return positions whose settlement date is after today."""
        today_str = today.isoformat()
        return [
            ap for ap in self._active.values()
            if ap.entry.event_date > today_str
        ]

    def get_positions_by_window(self, window: WindowSource | str) -> list[ActivePosition]:
        """Return positions entered from a specific trading window."""
        w = window.value if hasattr(window, "value") else window
        return [
            ap for ap in self._active.values()
            if ap.entry.window_source == w
        ]

    def get_positions_needing_revaluation(
        self, exclude_states: set[PositionState] | None = None,
    ) -> list[ActivePosition]:
        """Return positions that should be revalued (not closed, not exited)."""
        exclude = exclude_states or {PositionState.CLOSED}
        return [
            ap for ap in self._active.values()
            if ap.state not in exclude
        ]

    @property
    def n_active(self) -> int:
        return len(self._active)

    def purge_settled(self, settled_date: date) -> int:
        """Remove all positions for a settlement date (after settlement)."""
        settled_str = settled_date.isoformat()
        to_remove = [
            pid for pid, ap in self._active.items()
            if ap.entry.event_date == settled_str
        ]
        for pid in to_remove:
            ap = self._active.pop(pid)
            self._ticker_index.pop(ap.entry.ticker, None)
        if to_remove:
            self._save_active()
            logger.info("Purged %d settled positions for %s", len(to_remove), settled_str)
        return len(to_remove)
