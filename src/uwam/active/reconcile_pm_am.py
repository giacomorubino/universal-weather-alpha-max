"""PM → AM reconciliation engine.

When the AM window runs (00z ECMWF, 4:30-5:30 AM ET), it re-evaluates
all positions opened by the PM window (12z ECMWF, 5:50-6:30 PM ET).

For each PM-held position, the reconciliation:
  1. Re-fetches ensemble (fresh 00z vintage)
  2. Re-computes geometry features
  3. Re-applies entry filters (frac_in >= 0.55, YES < 30c, B-only)
  4. Classifies: STILL_VALID / WEAKENED / INVALIDATED / OUTRANKED
  5. Outputs a PositionDecision via the policy engine

This is the first concrete active-management module and highest-priority
improvement because:
  - PM opens next-day positions with 12z data
  - By AM, 00z data is available (fresher by 12 hours)
  - If 00z materially disagrees, the PM thesis may be invalid
"""
from __future__ import annotations

import logging
from datetime import date, datetime
from zoneinfo import ZoneInfo

import numpy as np

from uwam.positions.models import (
    PositionDecision,
    PositionAction,
    PositionState,
    WindowSource,
    RevaluationSnapshot,
)
from uwam.positions.store import ActivePosition, PositionStore
from uwam.active.revalue import revalue_position
from uwam.active.policy import evaluate_position, PolicyConfig, DEFAULT_POLICY_CONFIG
from uwam.features.geometry import compute_geometry_features

logger = logging.getLogger(__name__)

# Entry filters (same as cycle.py)
MIN_FRAC_IN_ENTRY = 0.55
MAX_YES_PRICE_ENTRY = 0.30


class ReconciliationResult:
    """Summary of PM→AM reconciliation."""

    def __init__(self):
        self.n_pm_positions: int = 0
        self.n_still_valid: int = 0
        self.n_weakened: int = 0
        self.n_invalidated: int = 0
        self.n_outranked: int = 0
        self.n_exit_signalled: int = 0
        self.n_reduce_signalled: int = 0
        self.n_hold: int = 0
        self.n_no_fresh_data: int = 0
        self.decisions: list[PositionDecision] = []
        self.revaluations: list[RevaluationSnapshot] = []

    def summary(self) -> dict:
        return {
            "n_pm_positions": self.n_pm_positions,
            "n_still_valid": self.n_still_valid,
            "n_weakened": self.n_weakened,
            "n_invalidated": self.n_invalidated,
            "n_outranked": self.n_outranked,
            "n_exit_signalled": self.n_exit_signalled,
            "n_reduce_signalled": self.n_reduce_signalled,
            "n_hold": self.n_hold,
            "n_no_fresh_data": self.n_no_fresh_data,
        }


def classify_pm_position(
    entry_frac_in: float,
    current_frac_in: float | None,
    still_qualifies: bool,
    current_rank: int | None,
    top_k: int = 10,
) -> str:
    """Classify a PM position based on AM revaluation.

    Returns one of: STILL_VALID, WEAKENED, INVALIDATED, OUTRANKED
    """
    if current_frac_in is None:
        return "NO_DATA"

    if not still_qualifies:
        return "INVALIDATED"

    # Check if significantly weakened
    deterioration = current_frac_in - entry_frac_in
    if deterioration < -0.15:
        return "WEAKENED"

    # Check if outranked
    if current_rank is not None and current_rank > top_k:
        return "OUTRANKED"

    return "STILL_VALID"


def reconcile_pm_positions(
    store: PositionStore,
    city_members: dict[str, np.ndarray],
    current_quotes: dict[str, dict],
    reval_cycle_id: str = "",
    policy_config: PolicyConfig = DEFAULT_POLICY_CONFIG,
    scored_universe: list[dict] | None = None,
) -> ReconciliationResult:
    """Reconcile all PM-held positions using fresh AM data.

    Args:
        store: Position store with active positions.
        city_members: Fresh AM ensemble members per city.
        current_quotes: Current quotes per ticker {'yes_bid': int, 'yes_ask': int}.
        reval_cycle_id: ID for this reconciliation cycle.
        policy_config: Policy thresholds.
        scored_universe: Current AM-scored universe for rank comparison.

    Returns:
        ReconciliationResult with decisions for each PM position.
    """
    result = ReconciliationResult()

    # Get PM-originated positions that target today (AM manages today's contracts)
    pm_positions = store.get_positions_by_window(WindowSource.PRIMARY_PM)
    result.n_pm_positions = len(pm_positions)

    if not pm_positions:
        logger.info("[reconcile] No PM positions to reconcile")
        return result

    logger.info("[reconcile] Evaluating %d PM positions", len(pm_positions))

    for position in pm_positions:
        entry = position.entry
        city = entry.city
        ticker = entry.ticker

        # Get fresh ensemble for this city
        members = city_members.get(city)
        if members is None or len(members) == 0:
            result.n_no_fresh_data += 1
            logger.warning("[reconcile] No AM ensemble for %s (%s)", ticker, city)
            continue

        # Re-compute geometry with fresh data
        valid = members[np.isfinite(members)]
        if len(valid) < 30:
            result.n_no_fresh_data += 1
            continue

        features = compute_geometry_features(
            members,
            entry.threshold_low,
            entry.threshold_high,
            entry.market_type,
            is_lower_tail=False,
        )
        if features is None:
            result.n_no_fresh_data += 1
            continue

        # Check if still qualifies under entry filters
        still_qualifies = (
            features.frac_in >= MIN_FRAC_IN_ENTRY
            # Note: we don't re-check YES price as it may have changed
            # and the position is already held. Focus on signal quality.
        )

        # Get current rank in AM universe
        current_rank = None
        if scored_universe:
            for i, item in enumerate(scored_universe):
                if item["ticker"] == ticker:
                    current_rank = i + 1
                    break

        # Classify
        classification = classify_pm_position(
            entry_frac_in=entry.entry_frac_in,
            current_frac_in=features.frac_in,
            still_qualifies=still_qualifies,
            current_rank=current_rank,
            top_k=policy_config.am_top_k,
        )

        # Update classification counts
        if classification == "STILL_VALID":
            result.n_still_valid += 1
        elif classification == "WEAKENED":
            result.n_weakened += 1
        elif classification == "INVALIDATED":
            result.n_invalidated += 1
        elif classification == "OUTRANKED":
            result.n_outranked += 1

        # Build revaluation
        current_quote = current_quotes.get(ticker)
        reval = revalue_position(
            position=position,
            current_members=members,
            current_quote=current_quote,
            observation=None,  # AM window → no intraday observations yet
            forecast_age_hours=8.5,  # 00z is ~8.5h old at 4:30 AM ET
            forecast_vintage="00z",
            reval_cycle_id=reval_cycle_id,
            scored_universe=scored_universe,
        )
        result.revaluations.append(reval)

        # Run policy engine
        decision = evaluate_position(
            position=position,
            reval=reval,
            config=policy_config,
            is_pm_am_reconciliation=True,
            am_still_qualifies=still_qualifies,
            decision_cycle_id=reval_cycle_id,
        )
        result.decisions.append(decision)

        # Count actions
        if decision.action == PositionAction.EXIT.value:
            result.n_exit_signalled += 1
        elif decision.action == PositionAction.REDUCE.value:
            result.n_reduce_signalled += 1
        else:
            result.n_hold += 1

        logger.info("[reconcile] %s | %s | frac_in: %.3f → %.3f | class=%s | action=%s",
                     ticker, city, entry.entry_frac_in, features.frac_in,
                     classification, decision.action)

    logger.info("[reconcile] Summary: %d PM → %d hold, %d reduce, %d exit, %d no_data",
                 result.n_pm_positions, result.n_hold,
                 result.n_reduce_signalled, result.n_exit_signalled,
                 result.n_no_fresh_data)

    return result
