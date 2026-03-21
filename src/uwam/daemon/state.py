"""Persistent daemon state — survives restarts via JSON file.

Tracks daily PnL, notional, held positions, error counts, and kill switch.
Loaded on startup, saved after every cycle.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, asdict
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)


@dataclass
class DaemonState:
    """Daemon state that persists across cycles and restarts."""

    current_date: str = ""                     # ISO date of current trading day
    last_cycle_utc: str = ""                   # ISO datetime of last completed cycle
    daily_pnl: float = 0.0                     # Realized PnL today (from settlements)
    daily_notional: float = 0.0                # Total notional traded today
    city_notional: dict[str, float] = field(default_factory=dict)
    held_tickers: list[str] = field(default_factory=list)
    consecutive_errors: int = 0
    total_cycles_today: int = 0
    killed: bool = False
    kill_reason: str = ""

    def reset_daily(self, new_date: date) -> None:
        """Reset daily counters for a new trading day."""
        self.current_date = new_date.isoformat()
        self.daily_pnl = 0.0
        self.daily_notional = 0.0
        self.city_notional = {}
        self.held_tickers = []
        self.total_cycles_today = 0
        self.consecutive_errors = 0

    @property
    def last_cycle_time(self) -> datetime | None:
        """Parse last_cycle_utc into a datetime, or None if never run."""
        if not self.last_cycle_utc:
            return None
        try:
            return datetime.fromisoformat(self.last_cycle_utc)
        except ValueError:
            return None

    def record_cycle(
        self,
        n_filled: int,
        notional: float,
        city_notionals: dict[str, float],
        new_tickers: list[str],
    ) -> None:
        """Update state after a completed cycle."""
        self.last_cycle_utc = datetime.now(ZoneInfo("UTC")).isoformat()
        self.total_cycles_today += 1
        self.daily_notional += notional
        for city, amt in city_notionals.items():
            self.city_notional[city] = self.city_notional.get(city, 0.0) + amt
        self.held_tickers.extend(new_tickers)
        self.consecutive_errors = 0

    def save(self, path: Path) -> None:
        """Atomically save state to JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump(asdict(self), f, indent=2, default=str)
        tmp.replace(path)
        logger.debug("State saved to %s", path)

    @classmethod
    def load(cls, path: Path) -> DaemonState:
        """Load state from JSON file, or return fresh state if missing/corrupt."""
        if not path.exists():
            logger.info("No state file at %s - starting fresh", path)
            return cls()
        try:
            with open(path) as f:
                data = json.load(f)
            # Only load known fields (ignore stale keys from older versions)
            known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
            state = cls(**known)
            logger.info("Loaded state: date=%s, cycles=%d, notional=$%.2f, held=%d tickers",
                        state.current_date, state.total_cycles_today,
                        state.daily_notional, len(state.held_tickers))
            return state
        except Exception as e:
            logger.warning("Failed to load state from %s: %s - starting fresh", path, e)
            return cls()
