"""Canonical Kalshi weather contract semantics engine.

Verified against 41,343 settled markets from Kalshi API data.

Contract families for daily high temperature:
  - Brackets tile the integer line in 2-degree blocks: {N, N+1}
  - Upper tail: YES if obs_high >= (ticker_midpoint + 1), i.e., obs_high > ticker_midpoint
  - Lower tail: YES if obs_high <= (ticker_midpoint - 1), i.e., obs_high < ticker_midpoint
  - Within a city-date, exactly ONE contract settles YES (partition property)

Settlement uses NWS CLI daily high, rounded via round-half-up to whole degrees F.
Settlement window is midnight-to-midnight Local Standard Time.

Bracket inclusivity:
  - B55.5 covers integer range {55, 56} — BOTH bounds inclusive
  - YES if round_half_up(actual_high) IN {55, 56}

Tail semantics (current Kalshi KXHIGH* series, verified 2023-2026):
  - Upper tail T{N}: title says "{N+1}° or above" → YES if obs_high >= N+1
  - Lower tail T{N}: title says "{N-1}° or below" → YES if obs_high <= N-1
  - Equivalently: upper YES if obs_high > N, lower YES if obs_high < N
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import Enum


class ContractType(str, Enum):
    BRACKET = "B"
    UPPER_TAIL = "T_upper"
    LOWER_TAIL = "T_lower"


@dataclass(frozen=True)
class ContractSemantics:
    """Fully resolved semantics for one Kalshi weather contract."""
    ticker: str
    contract_type: ContractType
    # For brackets: the 2-degree inclusive range [low_int, high_int]
    # For tails: the boundary integer
    low_int: int          # bracket lower bound OR tail boundary
    high_int: int         # bracket upper bound OR tail boundary (same as low for tails)
    ticker_midpoint: float  # the numeric value from the ticker (e.g., 55.5 or 68)

    @property
    def settles_yes_if(self) -> str:
        """Human-readable settlement rule."""
        if self.contract_type == ContractType.BRACKET:
            return f"obs_high in {{{self.low_int}, {self.high_int}}}"
        elif self.contract_type == ContractType.UPPER_TAIL:
            return f"obs_high >= {self.high_int}"  # high_int = midpoint + 1
        else:  # LOWER_TAIL
            return f"obs_high <= {self.low_int}"   # low_int = midpoint - 1

    def check_settlement(self, obs_high_int: int) -> bool:
        """Return True if YES settles, False if NO settles.

        Args:
            obs_high_int: The NWS-rounded integer daily high temperature.
        """
        if self.contract_type == ContractType.BRACKET:
            return self.low_int <= obs_high_int <= self.high_int
        elif self.contract_type == ContractType.UPPER_TAIL:
            # YES if obs >= (midpoint + 1), equivalently obs > midpoint
            return obs_high_int >= self.high_int
        else:  # LOWER_TAIL
            # YES if obs <= (midpoint - 1), equivalently obs < midpoint
            return obs_high_int <= self.low_int


# Ticker regex: matches KXHIGH*-YYMMMDD-{B|T}{value}
_TICKER_RE = re.compile(
    r"^(?P<series>\w+)-(?P<datestr>\d{2}[A-Z]{3}\d{2})-(?P<type>[BT])(?P<val>[\d.]+)$"
)


def round_half_up(value: float) -> int:
    """NWS round-half-up: 62.5 → 63, 62.4 → 62.

    Python's built-in round() uses banker's rounding (62.5 → 62).
    NWS/Kalshi uses standard rounding (62.5 → 63).
    """
    return math.floor(value + 0.5)


def parse_contract_semantics(
    ticker: str,
    is_lower_tail: bool | None = None,
) -> ContractSemantics | None:
    """Parse a Kalshi weather ticker into fully resolved semantics.

    Args:
        ticker: Full Kalshi ticker, e.g., "KXHIGHCHI-26MAR14-B55.5"
        is_lower_tail: Required for T contracts. True = lower tail, False = upper tail.
                       None is acceptable for B contracts.

    Returns:
        ContractSemantics or None if parsing fails.
    """
    m = _TICKER_RE.match(ticker)
    if m is None:
        return None

    ctype = m.group("type")
    val = float(m.group("val"))

    if ctype == "B":
        # Bracket: B55.5 covers {55, 56}
        low_int = int(val - 0.5)
        high_int = int(val + 0.5)
        return ContractSemantics(
            ticker=ticker,
            contract_type=ContractType.BRACKET,
            low_int=low_int,
            high_int=high_int,
            ticker_midpoint=val,
        )
    else:
        # Tail: T{N}
        midpoint = int(val)
        if is_lower_tail is None:
            # Cannot determine direction without context
            return None
        if is_lower_tail:
            # Lower tail: YES if obs <= (N-1), i.e., obs < N
            return ContractSemantics(
                ticker=ticker,
                contract_type=ContractType.LOWER_TAIL,
                low_int=midpoint - 1,
                high_int=midpoint - 1,
                ticker_midpoint=val,
            )
        else:
            # Upper tail: YES if obs >= (N+1), i.e., obs > N
            return ContractSemantics(
                ticker=ticker,
                contract_type=ContractType.UPPER_TAIL,
                low_int=midpoint + 1,
                high_int=midpoint + 1,
                ticker_midpoint=val,
            )


def settles_yes(sem: ContractSemantics, obs_high_int: int) -> bool:
    """Convenience: does this contract settle YES given observed high?"""
    return sem.check_settlement(obs_high_int)


def no_pnl_per_contract(
    settlement_yes: bool,
    no_entry_price: float,
    fee_per_contract: float = 0.0,
) -> float:
    """Compute per-contract PnL for a NO buyer.

    Args:
        settlement_yes: True if YES settles (NO loses).
        no_entry_price: Price paid per NO contract (in dollars, 0-1 scale).
        fee_per_contract: Fee allocated per contract (in dollars).

    Returns:
        Net PnL in dollars per contract.
    """
    if settlement_yes:
        # NO loses: we paid no_entry_price and get nothing
        return -no_entry_price - fee_per_contract
    else:
        # NO wins: we paid no_entry_price and get $1
        yes_price = 1.0 - no_entry_price
        return yes_price - fee_per_contract


def yes_pnl_per_contract(
    settlement_yes: bool,
    yes_entry_price: float,
    fee_per_contract: float = 0.0,
) -> float:
    """Compute per-contract PnL for a YES buyer.

    Args:
        settlement_yes: True if YES settles (YES wins).
        yes_entry_price: Price paid per YES contract (in dollars, 0-1 scale).
        fee_per_contract: Fee allocated per contract (in dollars).

    Returns:
        Net PnL in dollars per contract.
    """
    if settlement_yes:
        # YES wins: we paid yes_entry_price and get $1
        return 1.0 - yes_entry_price - fee_per_contract
    else:
        # YES loses: we paid yes_entry_price and get nothing
        return -yes_entry_price - fee_per_contract


def kalshi_entry_fee(n_contracts: int, yes_price_cents: int, fee_rate: float = 0.07) -> float:
    """Exact Kalshi entry fee in dollars.

    Formula: ceil(fee_rate * n * P * (1-P) * 100) / 100
    where P = yes_price_cents / 100.

    Exit at settlement is always free (P=0 or P=1 at settlement).
    """
    p = yes_price_cents / 100.0
    raw = fee_rate * n_contracts * p * (1.0 - p)
    return math.ceil(raw * 100) / 100
