"""Market-based safety rails — secondary, NOT primary.

These are emergency controls layered on top of model/observation-based exits.
They should NOT be the primary decision engine.

Triggers:
  - Adverse mark-to-market move beyond threshold with no model support
  - Spread blowout (illiquidity)
  - Quote instability
  - Massive drift from entry with no refreshed support

These fail closed: if in doubt, they trigger (better to exit than hold blindly).
But they should not churn unnecessarily.
"""
from __future__ import annotations

from dataclasses import dataclass
from uwam.positions.store import ActivePosition
from uwam.positions.models import RevaluationSnapshot


@dataclass(frozen=True)
class MarketStopConfig:
    """Market-based stop thresholds."""
    # Adverse MTM move: if current no_bid is X cents below entry price
    # AND model doesn't strongly support holding
    max_adverse_cents: int = 15         # 15c adverse move
    # Spread blowout threshold
    max_spread_cents: int = 20          # 20c spread = illiquid
    # If can't get any quote at all
    no_quote_exit: bool = True
    # Massive drift: current no_ask is much higher than entry price
    # (price moved strongly against us)
    max_entry_drift_cents: int = 25     # entry was 70c, now 95c → something is very wrong


DEFAULT_MARKET_STOP_CONFIG = MarketStopConfig()


@dataclass
class MarketStopResult:
    """Result of market stop evaluation."""
    triggered: bool = False
    reason: str = ""
    adverse_move_cents: int | None = None
    current_spread_cents: int | None = None


def evaluate_market_stops(
    position: ActivePosition,
    reval: RevaluationSnapshot,
    config: MarketStopConfig = DEFAULT_MARKET_STOP_CONFIG,
) -> MarketStopResult:
    """Evaluate market-based safety rails for a position.

    These are checked AFTER the policy engine and can override HOLD.
    They should not override EXIT (already exiting).

    Args:
        position: Active position.
        reval: Current revaluation.
        config: Stop thresholds.

    Returns:
        MarketStopResult indicating whether a stop was triggered.
    """
    entry = position.entry
    result = MarketStopResult()

    # ── 1. No quote available ──
    if config.no_quote_exit:
        if reval.current_no_bid is None and reval.current_no_ask is None:
            if not reval.has_fresh_quote:
                result.triggered = True
                result.reason = "no_quote_available"
                return result

    # ── 2. Spread blowout ──
    if reval.current_spread_cents is not None:
        result.current_spread_cents = reval.current_spread_cents
        if reval.current_spread_cents > config.max_spread_cents:
            result.triggered = True
            result.reason = f"spread_blowout={reval.current_spread_cents}c"
            return result

    # ── 3. Adverse mark-to-market move ──
    # If current NO bid (what we could sell at) is much lower than entry price
    if reval.current_no_bid is not None and entry.entry_limit_price_cents > 0:
        adverse = entry.entry_limit_price_cents - reval.current_no_bid
        result.adverse_move_cents = adverse
        if adverse > config.max_adverse_cents:
            # Only trigger if model doesn't strongly support holding
            model_strong = (
                reval.current_score is not None
                and reval.current_score >= 0.60  # still decent frac_in
                and (reval.edge_deterioration_abs is None
                     or reval.edge_deterioration_abs > -0.10)
            )
            if not model_strong:
                result.triggered = True
                result.reason = f"adverse_mtm={adverse}c_no_model_support"
                return result

    # ── 4. Massive entry drift ──
    # If the NO ask is now much higher than our entry, the market moved
    # strongly against our position
    if reval.current_no_ask is not None and entry.entry_limit_price_cents > 0:
        drift = reval.current_no_ask - entry.entry_limit_price_cents
        if drift > config.max_entry_drift_cents:
            result.triggered = True
            result.reason = f"massive_drift={drift}c"
            return result

    return result
