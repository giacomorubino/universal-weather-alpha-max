"""Active management policy engine — HOLD / REDUCE / EXIT decisions.

Prioritized decision logic:
  1. Hard invalidation (immediate exit)
  2. Negative current EV / severe deterioration
  3. Stale-information risk
  4. Observation contradiction (same-day)
  5. Capital reallocation opportunity
  6. Default: HOLD

Model-based edge deterioration comes first.
Price-based stops are only secondary safety rails (see market_stops.py).

Every threshold is either:
  - conservatively chosen (not optimized)
  - documented with rationale
  - testable via replay
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo

from uwam.positions.models import (
    PositionAction,
    PositionDecision,
    PositionState,
    StalenessClass,
    PositionCategory,
)
from uwam.positions.store import ActivePosition

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PolicyConfig:
    """Policy thresholds. Conservative defaults, not optimized.

    Rationale for each threshold is documented inline.
    """
    # ── Frac_in deterioration ──
    # Entry requires frac_in >= 0.55. If frac_in drops by > 0.20 (to ~0.35),
    # the signal is materially weaker. This is a conservative threshold.
    frac_in_deterioration_exit: float = -0.25   # absolute drop to trigger exit
    frac_in_deterioration_reduce: float = -0.15  # absolute drop to trigger reduce
    frac_in_minimum_hold: float = 0.30          # below this, exit regardless

    # ── Price-based EV proxy ──
    # If we could sell NO at current bid and it's below our entry price,
    # we're mark-to-market negative. Combined with weak signal → exit.
    # mtm_loss_with_weak_signal = True if both price and signal deteriorated.
    mtm_loss_cents_threshold: int = 5   # 5c adverse move as concern threshold

    # ── Staleness-based actions ──
    # STALE same-day positions should be reduced (not exited outright)
    # UNTRUSTWORTHY → exit
    stale_same_day_action: str = PositionAction.REDUCE.value
    untrustworthy_action: str = PositionAction.EXIT.value

    # ── Observation danger ──
    danger_score_exit: float = 0.8      # very high danger → exit
    danger_score_reduce: float = 0.6    # moderate danger → reduce

    # ── Rank deterioration ──
    # If a held position falls below this rank AND capital is constrained
    rank_exit_threshold: int = 30       # if ranked below 30, consider exit
    capital_constrained: bool = False    # set True if at daily/city limit

    # ── PM→AM reconciliation specific ──
    # A PM position that no longer qualifies under AM filters
    am_invalidation_action: str = PositionAction.EXIT.value
    # A PM position that AM would rank below top-k and is weakened
    am_outranked_reduce: bool = True
    am_top_k: int = 10

    # ── Reduce fraction ──
    reduce_fraction: float = 0.5        # reduce to 50% of current position

    # ── Do not exit within N minutes of entry (avoid churn) ──
    min_hold_minutes: float = 30.0


DEFAULT_POLICY_CONFIG = PolicyConfig()


def evaluate_position(
    position: ActivePosition,
    reval: "RevaluationSnapshot",
    config: PolicyConfig = DEFAULT_POLICY_CONFIG,
    is_pm_am_reconciliation: bool = False,
    am_still_qualifies: bool = True,
    decision_cycle_id: str = "",
) -> PositionDecision:
    """Evaluate a single position and produce a policy decision.

    Args:
        position: The active position to evaluate.
        reval: Fresh revaluation snapshot.
        config: Policy thresholds.
        is_pm_am_reconciliation: True if this is an AM recheck of a PM position.
        am_still_qualifies: True if ticker still passes AM entry filters.
        decision_cycle_id: ID of the decision cycle.

    Returns:
        PositionDecision with action, new state, and reasons.
    """
    # Import here to avoid circular
    from uwam.positions.models import RevaluationSnapshot

    entry = position.entry
    now_utc = datetime.now(ZoneInfo("UTC"))

    decision = PositionDecision(
        position_id=entry.position_id,
        ticker=entry.ticker,
        decision_ts_utc=now_utc.isoformat(),
        decision_cycle_id=decision_cycle_id,
        entry_snapshot_id=entry.position_id,
    )

    reasons = []
    action = PositionAction.HOLD
    new_state = PositionState.OPEN_VALIDATED

    # ── Check minimum hold time ──
    if entry.entry_ts_utc:
        try:
            entry_ts = datetime.fromisoformat(entry.entry_ts_utc)
            hold_minutes = (now_utc - entry_ts).total_seconds() / 60.0
            if hold_minutes < config.min_hold_minutes:
                # Too early to manage — just hold
                decision.action = PositionAction.HOLD.value
                decision.new_state = PositionState.OPEN_FRESH.value
                decision.reasons = ["min_hold_period"]
                decision.primary_trigger = "min_hold_period"
                return decision
        except (ValueError, TypeError):
            pass

    # ═══════════════════════════════════════════════════════════
    # PRIORITY 1: Hard invalidation
    # ═══════════════════════════════════════════════════════════

    # 1a. PM→AM reconciliation: ticker no longer qualifies
    if is_pm_am_reconciliation and not am_still_qualifies:
        # Check if signal is also deteriorated
        if (reval.current_score is not None
                and reval.current_score < config.frac_in_minimum_hold):
            action = PositionAction.EXIT
            new_state = PositionState.EXIT_SIGNALLED
            reasons.append("am_invalidated_and_weak_signal")
        elif reval.current_score is None:
            action = PositionAction.EXIT
            new_state = PositionState.EXIT_SIGNALLED
            reasons.append("am_invalidated_no_fresh_score")
        else:
            # Still has some signal but no longer qualifies
            action = PositionAction.REDUCE
            new_state = PositionState.REDUCE_SIGNALLED
            reasons.append("am_invalidated_but_residual_signal")

    # 1b. Observation contradiction (same-day, very high danger)
    if (entry.position_category == PositionCategory.SAME_DAY.value
            and reval.observation_contradiction
            and reval.observation_danger_score is not None
            and reval.observation_danger_score >= config.danger_score_exit):
        action = PositionAction.EXIT
        new_state = PositionState.EXIT_SIGNALLED
        reasons.append(f"observation_contradiction_danger={reval.observation_danger_score:.2f}")

    # ═══════════════════════════════════════════════════════════
    # PRIORITY 2: Severe edge deterioration
    # ═══════════════════════════════════════════════════════════

    if action == PositionAction.HOLD:
        # 2a. frac_in dropped below minimum
        if (reval.current_score is not None
                and reval.current_score < config.frac_in_minimum_hold):
            action = PositionAction.EXIT
            new_state = PositionState.EXIT_SIGNALLED
            reasons.append(f"frac_in_below_minimum={reval.current_score:.3f}")

        # 2b. Large frac_in deterioration → exit
        elif (reval.edge_deterioration_abs is not None
              and reval.edge_deterioration_abs <= config.frac_in_deterioration_exit):
            action = PositionAction.EXIT
            new_state = PositionState.EXIT_SIGNALLED
            reasons.append(f"frac_in_deterioration={reval.edge_deterioration_abs:.3f}")

        # 2c. Moderate frac_in deterioration → reduce
        elif (reval.edge_deterioration_abs is not None
              and reval.edge_deterioration_abs <= config.frac_in_deterioration_reduce):
            action = PositionAction.REDUCE
            new_state = PositionState.OPEN_WEAKENED
            reasons.append(f"frac_in_weakened={reval.edge_deterioration_abs:.3f}")

    # ═══════════════════════════════════════════════════════════
    # PRIORITY 3: Staleness-based actions
    # ═══════════════════════════════════════════════════════════

    if action == PositionAction.HOLD:
        overall = reval.overall_staleness
        if overall == StalenessClass.UNTRUSTWORTHY.value:
            action = PositionAction(config.untrustworthy_action)
            new_state = PositionState.EXIT_SIGNALLED
            reasons.append("data_untrustworthy")
        elif overall == StalenessClass.STALE.value:
            if entry.position_category == PositionCategory.SAME_DAY.value:
                action = PositionAction(config.stale_same_day_action)
                new_state = PositionState.OPEN_STALE
                reasons.append("same_day_data_stale")
            else:
                new_state = PositionState.OPEN_STALE
                reasons.append("next_day_data_stale_but_holding")

    # ═══════════════════════════════════════════════════════════
    # PRIORITY 4: Observation danger (moderate, same-day)
    # ═══════════════════════════════════════════════════════════

    if (action == PositionAction.HOLD
            and entry.position_category == PositionCategory.SAME_DAY.value
            and reval.observation_danger_score is not None):
        if reval.observation_danger_score >= config.danger_score_reduce:
            action = PositionAction.REDUCE
            new_state = PositionState.REDUCE_SIGNALLED
            reasons.append(f"observation_danger={reval.observation_danger_score:.2f}")

    # ═══════════════════════════════════════════════════════════
    # PRIORITY 5: Rank-based reallocation (if capital constrained)
    # ═══════════════════════════════════════════════════════════

    if (action == PositionAction.HOLD
            and config.capital_constrained
            and reval.current_rank is not None
            and reval.current_rank > config.rank_exit_threshold):
        # Weak position, capital constrained
        if (reval.edge_deterioration_abs is not None
                and reval.edge_deterioration_abs < 0):
            action = PositionAction.EXIT
            new_state = PositionState.EXIT_SIGNALLED
            reasons.append(f"outranked_rank={reval.current_rank}_capital_constrained")

    # ═══════════════════════════════════════════════════════════
    # FALLBACK: HOLD with appropriate state
    # ═══════════════════════════════════════════════════════════

    if action == PositionAction.HOLD and not reasons:
        # Only set fallback state if no prior rule already assigned one
        if reval.overall_staleness == StalenessClass.AGING.value:
            new_state = PositionState.OPEN_VALIDATED
            reasons.append("validated_but_aging")
        elif reval.overall_staleness == StalenessClass.FRESH.value:
            new_state = PositionState.OPEN_VALIDATED
            reasons.append("validated_fresh")
        else:
            new_state = PositionState.OPEN_VALIDATED
            reasons.append("hold_default")

    # ── Build decision ──
    decision.action = action.value
    decision.new_state = new_state.value
    decision.reasons = reasons
    decision.primary_trigger = reasons[0] if reasons else "none"

    # Populate metrics
    decision.entry_ev_proxy = entry.entry_score
    decision.current_ev_proxy = reval.current_score
    decision.deterioration_abs = reval.edge_deterioration_abs
    decision.staleness_class = reval.overall_staleness
    decision.danger_score = reval.observation_danger_score

    # Reduce details
    if action == PositionAction.REDUCE:
        current_count = position.current_count
        target = max(1, int(current_count * (1.0 - config.reduce_fraction)))
        decision.reduce_target_count = target
        decision.reduce_qty = current_count - target

    return decision
