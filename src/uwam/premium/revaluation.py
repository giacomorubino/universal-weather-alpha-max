"""Premium-data-enhanced position revaluation.

Extends the base revaluation engine with multi-model disagreement
diagnostics. For each held position, computes:

  1. ECMWF frac_in refresh (base behavior, unchanged)
  2. Multi-model disagreement (W, D², R)
  3. Disagreement-aware edge assessment
  4. Premium-variable regime flags (CAPE, cloud, wind)

The revaluation does NOT make hold/exit decisions — that stays in
the policy engine. This module provides richer inputs to policy.

Phase 3 integration points:
  - ActiveManager calls premium_revalue_position() instead of revalue_position()
  - Policy engine receives DisagreementMetrics in the revaluation snapshot
  - Disagreement can trigger reduce/exit via enhanced policy rules
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime
from zoneinfo import ZoneInfo

import numpy as np

from uwam.features.geometry import compute_geometry_features
from uwam.premium.fetcher import MultiModelResult, ModelFetchResult
from uwam.premium.disagreement import (
    compute_disagreement,
    should_veto_trade,
    compute_size_haircut,
    DisagreementMetrics,
)

logger = logging.getLogger(__name__)


@dataclass
class PremiumRevaluation:
    """Extended revaluation snapshot with multi-model data.

    Augments the base RevaluationSnapshot with disagreement metrics
    and premium-variable regime indicators.
    """
    # ── Identity ──
    ticker: str = ""
    city: str = ""
    target_date: str = ""
    reval_ts_utc: str = ""
    reval_cycle_id: str = ""

    # ── Base ECMWF revaluation (same as existing) ──
    ecmwf_frac_in: float | None = None
    ecmwf_ens_mean: float | None = None
    ecmwf_ens_std: float | None = None
    ecmwf_n_members: int = 0
    has_ecmwf: bool = False

    # ── Multi-model summary ──
    n_models: int = 0
    model_means: dict[str, float] = field(default_factory=dict)
    model_stds: dict[str, float] = field(default_factory=dict)
    model_frac_ins: dict[str, float] = field(default_factory=dict)

    # ── Disagreement metrics ──
    mu_bar: float | None = None          # consensus mean
    W: float | None = None               # within-model variance
    D_sq: float | None = None            # between-model variance
    R: float | None = None               # disagreement ratio
    max_min_spread: float | None = None  # max model mean - min model mean
    frac_in_consensus: float | None = None  # weighted frac_in
    frac_in_std: float | None = None     # dispersion of frac_in across models
    frac_in_min: float | None = None
    frac_in_max: float | None = None

    # ── Gating ──
    any_gate_triggered: bool = False
    gate_details: str = ""
    veto_recommended: bool = False
    haircut_fraction: float = 0.0

    # ── Entry comparison ──
    entry_frac_in: float | None = None
    frac_in_change: float | None = None     # current ecmwf - entry
    consensus_change: float | None = None   # current consensus - entry

    # ── Regime indicators (Phase 5 placeholder) ──
    cape_mean: float | None = None          # per-member CAPE
    cloud_cover_mean: float | None = None
    precipitation_prob: float | None = None

    # ── Position assessment ──
    assessment: str = "unknown"   # STRONG, OK, WEAKENED, DETERIORATED, EXIT_RECOMMENDED

    def to_dict(self) -> dict:
        def _f(v):
            if v is None:
                return None
            if isinstance(v, float) and not np.isfinite(v):
                return None
            return round(float(v), 4) if isinstance(v, float) else v

        return {
            "ticker": self.ticker,
            "city": self.city,
            "target_date": self.target_date,
            "reval_ts_utc": self.reval_ts_utc,
            "n_models": self.n_models,
            "ecmwf_frac_in": _f(self.ecmwf_frac_in),
            "mu_bar": _f(self.mu_bar),
            "R": _f(self.R),
            "max_min_spread": _f(self.max_min_spread),
            "frac_in_consensus": _f(self.frac_in_consensus),
            "frac_in_std": _f(self.frac_in_std),
            "frac_in_range": f"[{_f(self.frac_in_min)}, {_f(self.frac_in_max)}]",
            "any_gate_triggered": self.any_gate_triggered,
            "veto_recommended": self.veto_recommended,
            "haircut_fraction": _f(self.haircut_fraction),
            "frac_in_change": _f(self.frac_in_change),
            "assessment": self.assessment,
            "model_means": {k: _f(v) for k, v in self.model_means.items()},
            "model_frac_ins": {k: _f(v) for k, v in self.model_frac_ins.items()},
        }


def premium_revalue_position(
    ticker: str,
    city: str,
    target_date: str,
    threshold_low: float,
    threshold_high: float,
    market_type: str,
    entry_frac_in: float,
    multi_result: MultiModelResult | None,
    ecmwf_members: np.ndarray | None = None,
    reval_cycle_id: str = "",
    min_frac_in_hold: float = 0.30,
    min_frac_in_ok: float = 0.55,
) -> PremiumRevaluation:
    """Compute premium-enhanced revaluation for one held position.

    Args:
        ticker: Contract ticker.
        city: City name.
        target_date: Settlement date (ISO).
        threshold_low, threshold_high: Bracket thresholds.
        market_type: "B" for bracket.
        entry_frac_in: frac_in at time of entry.
        multi_result: MultiModelResult from fetch_multi_model() (or None).
        ecmwf_members: ECMWF member array if fetched separately.
        reval_cycle_id: Cycle identifier.
        min_frac_in_hold: Below this, position is DETERIORATED.
        min_frac_in_ok: Below this but above hold, position is WEAKENED.

    Returns:
        PremiumRevaluation with full multi-model assessment.
    """
    now_utc = datetime.now(ZoneInfo("UTC")).isoformat()
    reval = PremiumRevaluation(
        ticker=ticker,
        city=city,
        target_date=target_date,
        reval_ts_utc=now_utc,
        reval_cycle_id=reval_cycle_id,
        entry_frac_in=entry_frac_in,
    )

    # ── 1. ECMWF refresh ──
    # If multi_result has ECMWF, use it. Otherwise use standalone ecmwf_members.
    ecmwf_result = None
    if multi_result and "ecmwf_ifs025" in multi_result.results:
        ecmwf_r = multi_result.results["ecmwf_ifs025"]
        if ecmwf_r.success and ecmwf_r.member_tmax is not None:
            ecmwf_members = ecmwf_r.member_tmax
            ecmwf_result = ecmwf_r

    if ecmwf_members is not None:
        valid = ecmwf_members[np.isfinite(ecmwf_members)]
        if len(valid) >= 5:
            features = compute_geometry_features(
                ecmwf_members, threshold_low, threshold_high,
                market_type, is_lower_tail=False,
            )
            if features is not None:
                reval.ecmwf_frac_in = features.frac_in
                reval.ecmwf_ens_mean = features.ens_mean
                reval.ecmwf_ens_std = features.ens_std
                reval.ecmwf_n_members = features.n_members
                reval.has_ecmwf = True
                reval.frac_in_change = features.frac_in - entry_frac_in

    # ── 2. Multi-model disagreement ──
    if multi_result and multi_result.n_models_ok >= 2:
        metrics = compute_disagreement(
            multi_result=multi_result,
            ticker=ticker,
            threshold_low=threshold_low,
            threshold_high=threshold_high,
            market_type=market_type,
        )

        reval.n_models = metrics.n_models
        reval.mu_bar = metrics.mu_bar
        reval.W = metrics.W
        reval.D_sq = metrics.D_sq
        reval.R = metrics.R
        reval.max_min_spread = metrics.max_min_spread
        reval.frac_in_consensus = metrics.frac_in_consensus
        reval.frac_in_std = metrics.frac_in_std
        reval.frac_in_min = metrics.frac_in_min
        reval.frac_in_max = metrics.frac_in_max

        # Per-model detail
        for mv in metrics.model_views:
            reval.model_means[mv.model_id] = mv.mu
            reval.model_stds[mv.model_id] = mv.sigma
            reval.model_frac_ins[mv.model_id] = mv.frac_in

        # Gating
        veto, reason = should_veto_trade(metrics)
        reval.any_gate_triggered = veto
        reval.gate_details = reason
        reval.veto_recommended = veto

        # Haircut
        _, haircut, _ = compute_size_haircut(metrics, 100)
        reval.haircut_fraction = haircut

        # Consensus change from entry
        if metrics.frac_in_consensus is not None:
            reval.consensus_change = metrics.frac_in_consensus - entry_frac_in

    elif multi_result:
        # Only 1 model available
        reval.n_models = multi_result.n_models_ok
        for mid, fr in multi_result.results.items():
            if fr.success:
                reval.model_means[mid] = fr.ens_mean
                reval.model_stds[mid] = fr.ens_std

    # ── 3. Position assessment ──
    reval.assessment = _assess_position(reval, min_frac_in_hold, min_frac_in_ok)

    return reval


def _assess_position(
    reval: PremiumRevaluation,
    min_hold: float,
    min_ok: float,
) -> str:
    """Classify position health based on all available data.

    Priority:
      1. If disagreement veto → EXIT_RECOMMENDED
      2. If ECMWF frac_in < min_hold → DETERIORATED
      3. If consensus frac_in < min_hold → DETERIORATED
      4. If any model shows frac_in=0 and disagreement high → WEAK
      5. If ECMWF frac_in >= min_ok and low disagreement → STRONG
      6. If ECMWF frac_in >= min_ok but some disagreement → OK
      7. If ECMWF frac_in in [min_hold, min_ok) → WEAKENED
      8. Otherwise → UNKNOWN
    """
    ecmwf = reval.ecmwf_frac_in

    # Exit recommendation from disagreement
    if reval.veto_recommended:
        return "EXIT_RECOMMENDED"

    # ECMWF below minimum hold
    if ecmwf is not None and ecmwf < min_hold:
        return "DETERIORATED"

    # Consensus below minimum (if available)
    if reval.frac_in_consensus is not None and reval.frac_in_consensus < min_hold:
        return "DETERIORATED"

    # Any model shows zero frac_in with high disagreement
    if (reval.frac_in_min is not None and reval.frac_in_min < 0.05
            and reval.R is not None and reval.R > 1.0):
        return "WEAK"

    # ECMWF above threshold
    if ecmwf is not None and ecmwf >= min_ok:
        if reval.R is not None and reval.R < 0.5:
            return "STRONG"
        elif reval.R is not None and reval.R < 1.0:
            return "OK"
        else:
            return "OK_WITH_DISAGREEMENT"

    # ECMWF weakened but above hold minimum
    if ecmwf is not None and ecmwf >= min_hold:
        return "WEAKENED"

    # No ECMWF data
    if ecmwf is None:
        if reval.frac_in_consensus is not None and reval.frac_in_consensus >= min_ok:
            return "OK_NO_ECMWF"
        return "UNKNOWN"

    return "UNKNOWN"


@dataclass
class PremiumRevaluationCycle:
    """Result of revaluing all held positions with premium data."""
    cycle_id: str
    cycle_ts_utc: str
    n_positions: int = 0
    n_models_fetched: int = 0
    revaluations: list[PremiumRevaluation] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def n_strong(self) -> int:
        return sum(1 for r in self.revaluations if r.assessment == "STRONG")

    @property
    def n_ok(self) -> int:
        return sum(1 for r in self.revaluations
                   if r.assessment in ("OK", "OK_WITH_DISAGREEMENT", "OK_NO_ECMWF"))

    @property
    def n_weak(self) -> int:
        return sum(1 for r in self.revaluations
                   if r.assessment in ("WEAKENED", "WEAK"))

    @property
    def n_exit(self) -> int:
        return sum(1 for r in self.revaluations
                   if r.assessment in ("DETERIORATED", "EXIT_RECOMMENDED"))

    def summary(self) -> str:
        return (f"Positions: {self.n_positions} | "
                f"Strong: {self.n_strong} | OK: {self.n_ok} | "
                f"Weak: {self.n_weak} | Exit: {self.n_exit}")

    def to_dict(self) -> dict:
        return {
            "cycle_id": self.cycle_id,
            "cycle_ts_utc": self.cycle_ts_utc,
            "n_positions": self.n_positions,
            "summary": self.summary(),
            "revaluations": [r.to_dict() for r in self.revaluations],
            "errors": self.errors,
        }
