"""Disagreement-enhanced policy engine.

Extends the base policy with multi-model disagreement rules.
This is a Phase 3 shadow overlay — it does not replace the base
policy but augments it with disagreement-aware decisions.

Integration:
  The daemon calls enhanced_evaluate() which:
    1. Runs the base policy (existing rules unchanged)
    2. If base says HOLD, checks disagreement gates
    3. If disagreement triggers, may upgrade to REDUCE or EXIT

This is additive only — disagreement never overrides an EXIT
decision to HOLD. It only makes conservative decisions.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from uwam.premium.revaluation import PremiumRevaluation

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DisagreementPolicyConfig:
    """Disagreement-specific policy thresholds.

    These are Phase 3 shadow thresholds — they will be refined
    via replay before going live.
    """
    # R ratio thresholds
    R_exit_threshold: float = 2.5      # R above this → recommend exit
    R_reduce_threshold: float = 1.5    # R above this → recommend reduce

    # Mean spread thresholds (°F)
    mean_spread_exit: float = 6.0      # model means differ by >6°F → exit
    mean_spread_reduce: float = 4.0    # model means differ by >4°F → reduce

    # frac_in dispersion
    frac_in_std_exit: float = 0.25     # very high frac_in disagreement → exit
    frac_in_std_reduce: float = 0.15   # moderate frac_in disagreement → reduce

    # Consensus weakening relative to entry
    consensus_drop_exit: float = -0.20  # consensus frac_in dropped by >0.20 → exit
    consensus_drop_reduce: float = -0.10  # dropped by >0.10 → reduce

    # Combined: ECMWF weakened AND disagreement
    ecmwf_weak_with_disagreement_exit: bool = True  # if ECMWF frac_in < 0.55 AND R > 1.0


DEFAULT_DISAGREEMENT_POLICY = DisagreementPolicyConfig()


@dataclass
class EnhancedDecision:
    """Decision from the disagreement-enhanced policy.

    The base policy decision is preserved. This adds a disagreement
    overlay that may upgrade HOLD → REDUCE or HOLD → EXIT.
    """
    # Base policy result (preserved)
    base_action: str = "hold"
    base_reasons: list[str] | None = None

    # Disagreement overlay
    disagreement_action: str = "hold"    # hold, reduce, exit
    disagreement_reasons: list[str] | None = None
    disagreement_triggered: bool = False

    # Final (most conservative)
    final_action: str = "hold"
    final_reasons: list[str] | None = None

    # Assessment from premium revaluation
    assessment: str = "unknown"

    def to_dict(self) -> dict:
        return {
            "base_action": self.base_action,
            "base_reasons": self.base_reasons,
            "disagreement_action": self.disagreement_action,
            "disagreement_reasons": self.disagreement_reasons,
            "disagreement_triggered": self.disagreement_triggered,
            "final_action": self.final_action,
            "final_reasons": self.final_reasons,
            "assessment": self.assessment,
        }


# Action severity ordering for "most conservative wins"
_ACTION_SEVERITY = {"hold": 0, "reduce": 1, "exit": 2}


def _more_severe(a: str, b: str) -> str:
    """Return the more conservative action."""
    return a if _ACTION_SEVERITY.get(a, 0) >= _ACTION_SEVERITY.get(b, 0) else b


def evaluate_disagreement_policy(
    reval: PremiumRevaluation,
    base_action: str = "hold",
    base_reasons: list[str] | None = None,
    config: DisagreementPolicyConfig = DEFAULT_DISAGREEMENT_POLICY,
) -> EnhancedDecision:
    """Evaluate disagreement-enhanced policy for one position.

    Args:
        reval: PremiumRevaluation for the position.
        base_action: Action from the existing policy engine ("hold", "reduce", "exit").
        base_reasons: Reasons from the base policy.
        config: Disagreement policy thresholds.

    Returns:
        EnhancedDecision with base + disagreement + final action.
    """
    decision = EnhancedDecision(
        base_action=base_action,
        base_reasons=base_reasons or [],
        assessment=reval.assessment,
    )

    reasons = []
    action = "hold"

    # Skip disagreement check if we don't have multi-model data
    if reval.n_models < 2:
        decision.disagreement_action = "hold"
        decision.disagreement_reasons = ["insufficient_models"]
        decision.final_action = base_action
        decision.final_reasons = list(base_reasons or [])
        return decision

    # ── Rule 1: Extreme R ratio ──
    if reval.R is not None:
        if reval.R > config.R_exit_threshold:
            action = _more_severe(action, "exit")
            reasons.append(f"R={reval.R:.2f}>{config.R_exit_threshold}")
        elif reval.R > config.R_reduce_threshold:
            action = _more_severe(action, "reduce")
            reasons.append(f"R={reval.R:.2f}>{config.R_reduce_threshold}")

    # ── Rule 2: Large model mean spread ──
    if reval.max_min_spread is not None:
        if reval.max_min_spread > config.mean_spread_exit:
            action = _more_severe(action, "exit")
            reasons.append(f"mean_spread={reval.max_min_spread:.1f}F>{config.mean_spread_exit}F")
        elif reval.max_min_spread > config.mean_spread_reduce:
            action = _more_severe(action, "reduce")
            reasons.append(f"mean_spread={reval.max_min_spread:.1f}F>{config.mean_spread_reduce}F")

    # ── Rule 3: frac_in dispersion ──
    if reval.frac_in_std is not None:
        if reval.frac_in_std > config.frac_in_std_exit:
            action = _more_severe(action, "exit")
            reasons.append(f"frac_in_std={reval.frac_in_std:.3f}>{config.frac_in_std_exit}")
        elif reval.frac_in_std > config.frac_in_std_reduce:
            action = _more_severe(action, "reduce")
            reasons.append(f"frac_in_std={reval.frac_in_std:.3f}>{config.frac_in_std_reduce}")

    # ── Rule 4: Consensus weakening from entry ──
    if reval.consensus_change is not None:
        if reval.consensus_change < config.consensus_drop_exit:
            action = _more_severe(action, "exit")
            reasons.append(f"consensus_drop={reval.consensus_change:+.3f}")
        elif reval.consensus_change < config.consensus_drop_reduce:
            action = _more_severe(action, "reduce")
            reasons.append(f"consensus_weakened={reval.consensus_change:+.3f}")

    # ── Rule 5: ECMWF weak AND disagreement present ──
    if (config.ecmwf_weak_with_disagreement_exit
            and reval.ecmwf_frac_in is not None
            and reval.ecmwf_frac_in < 0.55
            and reval.R is not None
            and reval.R > 1.0):
        action = _more_severe(action, "exit")
        reasons.append(f"ecmwf_weak={reval.ecmwf_frac_in:.3f}_with_R={reval.R:.2f}")

    # ── Set disagreement decision ──
    decision.disagreement_action = action
    decision.disagreement_reasons = reasons
    decision.disagreement_triggered = action != "hold"

    # ── Final: most conservative of base and disagreement ──
    final = _more_severe(base_action, action)
    decision.final_action = final

    all_reasons = list(base_reasons or [])
    if reasons:
        all_reasons.extend([f"disagreement:{r}" for r in reasons])
    decision.final_reasons = all_reasons

    if decision.disagreement_triggered:
        logger.info("[policy] %s: disagreement %s (base=%s) → final=%s | %s",
                     reval.ticker, action, base_action, final,
                     "; ".join(reasons))

    return decision
