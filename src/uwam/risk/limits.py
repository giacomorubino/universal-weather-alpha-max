"""Risk limits — enforces daily loss, city caps, and kill switch."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any


@dataclass
class RiskLimits:
    """Tracks daily risk state and enforces limits.

    Accepts any config object with these attributes:
      - bankroll, daily_loss_limit, kill_switch_drawdown_pct
      - max_daily_notional, max_city_notional, max_concurrent_positions
    Works with both StrategyConfig and RemediatedConfig.
    """
    config: Any
    daily_pnl: float = 0.0
    daily_notional: float = 0.0
    city_notional: dict[str, float] = field(default_factory=dict)
    cumulative_pnl: float = 0.0
    peak_equity: float = 0.0
    current_date: date | None = None
    n_concurrent: int = 0
    killed: bool = False
    kill_reason: str = ""

    def reset_daily(self, new_date: date):
        """Reset daily counters."""
        self.daily_pnl = 0.0
        self.daily_notional = 0.0
        self.city_notional = {}
        self.current_date = new_date

    @property
    def current_equity(self) -> float:
        return self.config.bankroll + self.cumulative_pnl

    def check_daily_loss(self) -> bool:
        """Returns True if daily loss limit breached."""
        return self.daily_pnl < -self.config.daily_loss_limit

    def check_kill_switch(self) -> bool:
        """Returns True if cumulative drawdown exceeds kill threshold."""
        equity = self.current_equity
        self.peak_equity = max(self.peak_equity, equity)
        if self.peak_equity > 0:
            dd_pct = (self.peak_equity - equity) / self.peak_equity * 100
            if dd_pct > self.config.kill_switch_drawdown_pct:
                self.killed = True
                self.kill_reason = f"drawdown {dd_pct:.1f}% > {self.config.kill_switch_drawdown_pct}%"
                return True
        return False

    def can_trade(self, city: str, notional: float) -> tuple[bool, str]:
        """Check if a trade is allowed under current limits."""
        if self.killed:
            return False, f"killed: {self.kill_reason}"

        if self.check_kill_switch():
            return False, f"killed: {self.kill_reason}"

        if self.check_daily_loss():
            return False, f"daily_loss_limit: {self.daily_pnl:.2f}"

        if self.daily_notional + notional > self.config.max_daily_notional:
            return False, "max_daily_notional"

        city_used = self.city_notional.get(city, 0.0)
        if city_used + notional > self.config.max_city_notional:
            return False, f"max_city_notional:{city}"

        if self.n_concurrent >= self.config.max_concurrent_positions:
            return False, "max_concurrent_positions"

        return True, ""

    def record_trade(self, city: str, notional: float, pnl: float = 0.0):
        """Record a trade for limit tracking."""
        self.daily_notional += notional
        self.daily_pnl += pnl
        self.cumulative_pnl += pnl
        self.city_notional[city] = self.city_notional.get(city, 0.0) + notional
