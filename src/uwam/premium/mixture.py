"""Model-level mixture pricing — Phase 4.

Combines model-level contract probabilities into a weighted mixture:

    p_mix(B) = Σ_k w_k * p_k(B)

where p_k(B) is model k's estimate of P(contract B settles YES),
derived from that model's member geometry.

Critical design principles:
  1. Combine at the MODEL level, not the member level.
     Member counts differ across models; they are not iid draws
     from one common distribution.
  2. Weights must be walk-forward or prior-only.
     Never optimize weights on the test set.
  3. Start with equal weights (Phase 2 default).
     Walk-forward weight estimation requires accumulated archive data.
  4. p_k(B) from raw frac_in is a concentration indicator, not a
     calibrated probability. The mixture frac_in is fed into the
     existing calibration pipeline to produce a true P(YES).

Two combination forms supported:
  A. Simple weighted mixture: p_mix = Σ w_k * p_k
  B. Optional logistic stacker: logit P = α + Σ β_k * p_k + γ'z
     (Phase 5+ only, after sufficient shadow archive)
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from uwam.features.geometry import compute_geometry_features, GeometryFeatures
from uwam.premium.fetcher import MultiModelResult, ModelFetchResult
from uwam.premium.model_metadata import PRODUCTION_MODELS, ALL_MODELS

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
#  MODEL-LEVEL CONTRACT PROBABILITY
# ═══════════════════════════════════════════════════════════════════

@dataclass
class ModelContractProb:
    """One model's probability estimate for one contract.

    p_raw is the raw geometry-derived estimate (frac_in for NO-side,
    1 - frac_in for YES-side). This is NOT a calibrated probability —
    it's a concentration indicator that feeds into calibration.
    """
    model_id: str
    frac_in: float          # fraction of members in bracket
    frac_above: float
    frac_below: float
    ens_mean: float
    ens_std: float
    n_members: int

    # Derived
    p_yes_raw: float = 0.0  # raw P(YES) proxy = frac_in (for bracket)
    p_no_raw: float = 0.0   # raw P(NO) proxy = 1 - frac_in

    @property
    def is_valid(self) -> bool:
        return np.isfinite(self.frac_in) and self.n_members >= 5


def compute_model_contract_prob(
    fetch_result: ModelFetchResult,
    threshold_low: float,
    threshold_high: float,
    market_type: str = "B",
    is_lower_tail: bool = False,
) -> ModelContractProb | None:
    """Compute one model's contract probability from its member data.

    Returns None if insufficient data.
    """
    if not fetch_result.success or fetch_result.member_tmax is None:
        return None

    features = compute_geometry_features(
        fetch_result.member_tmax,
        threshold_low, threshold_high,
        market_type, is_lower_tail,
    )
    if features is None:
        return None

    return ModelContractProb(
        model_id=fetch_result.model_id,
        frac_in=features.frac_in,
        frac_above=features.frac_above,
        frac_below=features.frac_below,
        ens_mean=features.ens_mean,
        ens_std=features.ens_std,
        n_members=features.n_members,
        p_yes_raw=features.frac_in,
        p_no_raw=1.0 - features.frac_in,
    )


# ═══════════════════════════════════════════════════════════════════
#  MODEL WEIGHTS
# ═══════════════════════════════════════════════════════════════════

class WeightScheme:
    """Named weight schemes."""
    EQUAL = "equal"
    SKILL_PRIOR = "skill_prior"
    WALK_FORWARD = "walk_forward"
    CUSTOM = "custom"


@dataclass
class MixtureWeights:
    """Model weights for the mixture.

    Weights are non-negative and sum to 1.
    """
    weights: dict[str, float]
    scheme: str = WeightScheme.EQUAL
    fitted_on: str = ""          # date range if walk-forward
    n_training_dates: int = 0
    notes: str = ""

    def __post_init__(self):
        self._validate()

    def _validate(self):
        if not self.weights:
            raise ValueError("weights must be non-empty")
        total = sum(self.weights.values())
        if total <= 0:
            raise ValueError(f"weights must sum to positive, got {total}")
        # Normalize
        for k in self.weights:
            self.weights[k] /= total
        # Verify
        if any(w < 0 for w in self.weights.values()):
            raise ValueError("weights must be non-negative")

    def __getitem__(self, model_id: str) -> float:
        return self.weights.get(model_id, 0.0)

    @property
    def model_ids(self) -> list[str]:
        return list(self.weights.keys())

    def to_dict(self) -> dict:
        return {
            "scheme": self.scheme,
            "weights": {k: round(v, 6) for k, v in self.weights.items()},
            "fitted_on": self.fitted_on,
            "n_training_dates": self.n_training_dates,
            "notes": self.notes,
        }

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: Path) -> "MixtureWeights":
        d = json.loads(path.read_text())
        return cls(
            weights=d["weights"],
            scheme=d.get("scheme", WeightScheme.CUSTOM),
            fitted_on=d.get("fitted_on", ""),
            n_training_dates=d.get("n_training_dates", 0),
            notes=d.get("notes", ""),
        )


def equal_weights(model_ids: list[str] | None = None) -> MixtureWeights:
    """Equal weights across production models."""
    ids = model_ids or list(PRODUCTION_MODELS)
    w = {mid: 1.0 / len(ids) for mid in ids}
    return MixtureWeights(weights=w, scheme=WeightScheme.EQUAL)


def skill_prior_weights() -> MixtureWeights:
    """Skill-weighted prior based on theoretical reasoning.

    ECMWF gets highest weight (best documented Tmax skill for US).
    GFS gets elevated weight (independent NWP, wider spread
    provides genuine uncertainty information).
    ICON and GEM are independent but less validated for US.

    These are ex-ante priors, not fitted on outcome data.
    """
    w = {
        "ecmwf_ifs025": 0.35,   # best documented, anchor
        "gfs025": 0.30,          # independent NWP, critical counterweight
        "icon_seamless": 0.20,   # independent but less US-validated
        "gem_global": 0.15,      # smallest ensemble, least US literature
    }
    return MixtureWeights(
        weights=w,
        scheme=WeightScheme.SKILL_PRIOR,
        notes="Ex-ante prior based on NWP literature, not fitted on outcomes",
    )


# ═══════════════════════════════════════════════════════════════════
#  MIXTURE PRICER
# ═══════════════════════════════════════════════════════════════════

@dataclass
class MixturePriceResult:
    """Result of model-level mixture pricing for one contract."""
    ticker: str
    city: str
    target_date: str
    threshold_low: float
    threshold_high: float

    # Per-model probabilities
    model_probs: dict[str, ModelContractProb] = field(default_factory=dict)
    n_models: int = 0

    # Mixture result
    weights_used: dict[str, float] = field(default_factory=dict)
    weight_scheme: str = ""

    # Weighted mixture scores
    frac_in_mixture: float = np.nan    # Σ w_k * frac_in_k
    p_yes_mixture: float = np.nan      # = frac_in_mixture (raw, pre-calibration)
    p_no_mixture: float = np.nan       # = 1 - frac_in_mixture

    # Spread-weighted alternative (gives more weight to wider ensembles)
    frac_in_spread_weighted: float = np.nan

    # Uncertainty in the mixture estimate
    frac_in_model_std: float = np.nan  # std of frac_in across models
    p_yes_range: float = np.nan        # max(p_k) - min(p_k)

    # Comparison with ECMWF-only
    ecmwf_frac_in: float | None = None
    mixture_vs_ecmwf: float | None = None  # frac_in_mixture - ecmwf_frac_in

    # Edge estimation (relative to market)
    yes_price: float | None = None     # market YES price
    no_price: float | None = None      # market NO price
    mixture_edge_no: float | None = None  # p_no_mixture - no_price (pre-fee)

    def to_dict(self) -> dict:
        def _f(v):
            if v is None:
                return None
            if isinstance(v, float) and not np.isfinite(v):
                return None
            return round(float(v), 6) if isinstance(v, float) else v

        return {
            "ticker": self.ticker,
            "city": self.city,
            "target_date": self.target_date,
            "n_models": self.n_models,
            "weight_scheme": self.weight_scheme,
            "frac_in_mixture": _f(self.frac_in_mixture),
            "p_no_mixture": _f(self.p_no_mixture),
            "frac_in_spread_weighted": _f(self.frac_in_spread_weighted),
            "frac_in_model_std": _f(self.frac_in_model_std),
            "ecmwf_frac_in": _f(self.ecmwf_frac_in),
            "mixture_vs_ecmwf": _f(self.mixture_vs_ecmwf),
            "mixture_edge_no": _f(self.mixture_edge_no),
            "weights_used": {k: _f(v) for k, v in self.weights_used.items()},
            "model_probs": {
                k: {
                    "frac_in": _f(v.frac_in),
                    "ens_mean": _f(v.ens_mean),
                    "ens_std": _f(v.ens_std),
                    "n_members": v.n_members,
                }
                for k, v in self.model_probs.items()
            },
        }


def compute_mixture_price(
    multi_result: MultiModelResult,
    ticker: str,
    threshold_low: float,
    threshold_high: float,
    market_type: str = "B",
    is_lower_tail: bool = False,
    weights: MixtureWeights | None = None,
    yes_price: float | None = None,
    no_price: float | None = None,
) -> MixturePriceResult:
    """Compute model-level mixture price for one contract.

    For each model with valid data, computes frac_in (geometry score),
    then forms the weighted mixture:
        frac_in_mix = Σ_k w_k * frac_in_k

    Also computes a spread-weighted alternative where models with
    wider ensemble spread (more realistic uncertainty) get upweighted:
        frac_in_spread = Σ_k w_k' * frac_in_k
        where w_k' ∝ w_k * sigma_k

    Args:
        multi_result: Multi-model fetch result.
        ticker: Contract ticker.
        threshold_low, threshold_high: Bracket bounds.
        market_type: "B" for bracket.
        is_lower_tail: For tail contracts.
        weights: Model weights. Defaults to equal weights.
        yes_price: Market YES price (0-1) for edge computation.
        no_price: Market NO price (0-1) for edge computation.

    Returns:
        MixturePriceResult with mixture scores and per-model detail.
    """
    if weights is None:
        weights = equal_weights()

    result = MixturePriceResult(
        ticker=ticker,
        city=multi_result.city,
        target_date=multi_result.target_date,
        threshold_low=threshold_low,
        threshold_high=threshold_high,
        weight_scheme=weights.scheme,
        yes_price=yes_price,
        no_price=no_price,
    )

    # Compute per-model probabilities
    for model_id, fetch_result in multi_result.results.items():
        prob = compute_model_contract_prob(
            fetch_result, threshold_low, threshold_high,
            market_type, is_lower_tail,
        )
        if prob and prob.is_valid:
            result.model_probs[model_id] = prob
            if model_id == "ecmwf_ifs025":
                result.ecmwf_frac_in = prob.frac_in

    result.n_models = len(result.model_probs)

    if result.n_models == 0:
        return result

    # ── Simple weighted mixture ──
    # Re-normalize weights to only include available models
    available = {mid: weights[mid] for mid in result.model_probs if weights[mid] > 0}
    if not available:
        # Fall back to equal among available
        available = {mid: 1.0 for mid in result.model_probs}

    w_total = sum(available.values())
    norm_weights = {mid: w / w_total for mid, w in available.items()}
    result.weights_used = norm_weights

    frac_in_mix = sum(
        norm_weights[mid] * result.model_probs[mid].frac_in
        for mid in norm_weights
    )
    result.frac_in_mixture = frac_in_mix
    result.p_yes_mixture = frac_in_mix
    result.p_no_mixture = 1.0 - frac_in_mix

    # ── Spread-weighted mixture ──
    # Upweight models with wider spreads (more realistic uncertainty)
    spread_weights = {}
    for mid in norm_weights:
        sigma = result.model_probs[mid].ens_std
        spread_weights[mid] = norm_weights[mid] * max(sigma, 0.1)
    sw_total = sum(spread_weights.values())
    if sw_total > 0:
        spread_weights = {mid: w / sw_total for mid, w in spread_weights.items()}
        result.frac_in_spread_weighted = sum(
            spread_weights[mid] * result.model_probs[mid].frac_in
            for mid in spread_weights
        )

    # ── Uncertainty metrics ──
    frac_ins = [result.model_probs[mid].frac_in for mid in norm_weights]
    result.frac_in_model_std = float(np.std(frac_ins))
    result.p_yes_range = max(frac_ins) - min(frac_ins)

    # ── ECMWF comparison ──
    if result.ecmwf_frac_in is not None:
        result.mixture_vs_ecmwf = frac_in_mix - result.ecmwf_frac_in

    # ── Edge vs market ──
    if no_price is not None:
        result.mixture_edge_no = result.p_no_mixture - no_price

    return result


# ═══════════════════════════════════════════════════════════════════
#  WALK-FORWARD WEIGHT ESTIMATION
# ═══════════════════════════════════════════════════════════════════

@dataclass
class WeightEstimationResult:
    """Result of walk-forward model weight estimation."""
    weights: MixtureWeights
    n_training_dates: int
    n_training_contracts: int
    training_period: str
    method: str

    # Per-model diagnostics
    model_brier_scores: dict[str, float] = field(default_factory=dict)
    model_hit_rates: dict[str, float] = field(default_factory=dict)
    model_mean_frac_in: dict[str, float] = field(default_factory=dict)

    # Mixture vs single-model comparison
    mixture_brier: float | None = None
    ecmwf_only_brier: float | None = None
    improvement_pct: float | None = None

    def to_dict(self) -> dict:
        def _f(v):
            if v is None:
                return None
            return round(float(v), 6) if isinstance(v, float) else v

        return {
            "weights": self.weights.to_dict(),
            "n_training_dates": self.n_training_dates,
            "n_training_contracts": self.n_training_contracts,
            "training_period": self.training_period,
            "method": self.method,
            "model_brier_scores": {k: _f(v) for k, v in self.model_brier_scores.items()},
            "model_hit_rates": {k: _f(v) for k, v in self.model_hit_rates.items()},
            "mixture_brier": _f(self.mixture_brier),
            "ecmwf_only_brier": _f(self.ecmwf_only_brier),
            "improvement_pct": _f(self.improvement_pct),
        }


def estimate_weights_brier(
    archived_data: list[dict],
    model_ids: list[str] | None = None,
    min_dates: int = 20,
) -> WeightEstimationResult | None:
    """Estimate model weights by minimizing Brier score on archived data.

    Each entry in archived_data should have:
      - "model_frac_ins": {model_id: frac_in}  (per-model geometry score)
      - "settled_yes": bool/int (1 if YES settled, 0 if NO)
      - "event_date": str
      - "ticker": str

    Uses constrained optimization: w_k >= 0, Σ w_k = 1.

    The Brier score for the mixture is:
      BS = (1/N) Σ_i (p_mix_i - y_i)²

    where p_mix_i = Σ_k w_k * frac_in_k_i

    This is convex in w, so gradient descent or scipy.optimize works.

    Args:
        archived_data: List of dicts with model-level frac_ins and settlement.
        model_ids: Models to include. Defaults to PRODUCTION_MODELS.
        min_dates: Minimum unique dates required.

    Returns:
        WeightEstimationResult or None if insufficient data.
    """
    if model_ids is None:
        model_ids = list(PRODUCTION_MODELS)

    # Filter to entries with all models present
    valid = []
    for entry in archived_data:
        frac_ins = entry.get("model_frac_ins", {})
        if all(mid in frac_ins for mid in model_ids):
            valid.append(entry)

    dates = set(e.get("event_date", "") for e in valid)
    if len(dates) < min_dates:
        logger.warning("Insufficient data for weight estimation: %d dates (need %d)",
                        len(dates), min_dates)
        return None

    # Build matrices
    n = len(valid)
    k = len(model_ids)
    F = np.zeros((n, k))  # frac_in matrix
    y = np.zeros(n)       # settlement vector

    for i, entry in enumerate(valid):
        for j, mid in enumerate(model_ids):
            F[i, j] = entry["model_frac_ins"][mid]
        y[i] = float(entry.get("settled_yes", 0))

    # Optimize: minimize Brier score subject to simplex constraint
    from scipy.optimize import minimize

    def brier_loss(w):
        p = F @ w  # mixture predictions
        return float(np.mean((p - y) ** 2))

    # Constraints: weights sum to 1, each >= 0
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bounds = [(0.0, 1.0)] * k
    w0 = np.ones(k) / k  # start from equal

    result = minimize(brier_loss, w0, method="SLSQP",
                      bounds=bounds, constraints=constraints)

    if not result.success:
        logger.warning("Weight optimization did not converge: %s", result.message)
        # Fall back to equal weights
        opt_w = np.ones(k) / k
    else:
        opt_w = result.x

    # Build weights dict
    w_dict = {mid: float(opt_w[j]) for j, mid in enumerate(model_ids)}

    # Per-model diagnostics
    model_brier = {}
    model_hit = {}
    model_mean_fi = {}
    for j, mid in enumerate(model_ids):
        p_k = F[:, j]
        model_brier[mid] = float(np.mean((p_k - y) ** 2))
        # Hit rate: how often frac_in >= 0.55 correctly predicts NO
        high_fi = p_k >= 0.55
        if np.sum(high_fi) > 0:
            model_hit[mid] = float(np.mean(y[high_fi] == 0))
        model_mean_fi[mid] = float(np.mean(p_k))

    # Mixture Brier
    p_mix = F @ opt_w
    mixture_brier = float(np.mean((p_mix - y) ** 2))

    # ECMWF-only Brier
    ecmwf_idx = model_ids.index("ecmwf_ifs025") if "ecmwf_ifs025" in model_ids else None
    ecmwf_brier = None
    improvement = None
    if ecmwf_idx is not None:
        ecmwf_brier = model_brier.get("ecmwf_ifs025")
        if ecmwf_brier and ecmwf_brier > 0:
            improvement = (ecmwf_brier - mixture_brier) / ecmwf_brier * 100

    date_range = sorted(dates)
    period = f"{date_range[0]} to {date_range[-1]}" if date_range else ""

    return WeightEstimationResult(
        weights=MixtureWeights(
            weights=w_dict,
            scheme=WeightScheme.WALK_FORWARD,
            fitted_on=period,
            n_training_dates=len(dates),
            notes=f"Brier-optimal on {len(valid)} contracts over {len(dates)} dates",
        ),
        n_training_dates=len(dates),
        n_training_contracts=len(valid),
        training_period=period,
        method="brier_minimization",
        model_brier_scores=model_brier,
        model_hit_rates=model_hit,
        model_mean_frac_in=model_mean_fi,
        mixture_brier=mixture_brier,
        ecmwf_only_brier=ecmwf_brier,
        improvement_pct=improvement,
    )


# ═══════════════════════════════════════════════════════════════════
#  MIXTURE-BASED SIGNAL SELECTION
# ═══════════════════════════════════════════════════════════════════

@dataclass
class MixtureSignal:
    """A trading signal derived from the model mixture."""
    ticker: str
    city: str
    target_date: str
    threshold_low: float
    threshold_high: float

    # Scores
    ecmwf_frac_in: float
    mixture_frac_in: float
    spread_weighted_frac_in: float
    frac_in_model_std: float

    # Disagreement
    n_models: int
    max_min_spread: float
    R: float

    # Market
    yes_price: float
    no_price: float

    # Edge (pre-calibration, pre-fee)
    mixture_edge_no: float  # p_no_mixture - no_price

    # Selection
    passes_ecmwf_threshold: bool   # ecmwf >= 0.55
    passes_mixture_threshold: bool  # mixture >= threshold
    passes_disagreement: bool       # no Tier 1 veto

    @property
    def is_actionable(self) -> bool:
        """Signal passes all filters."""
        return (self.passes_ecmwf_threshold
                and self.passes_mixture_threshold
                and self.passes_disagreement)

    def to_dict(self) -> dict:
        def _f(v):
            return round(float(v), 4) if isinstance(v, float) and np.isfinite(v) else v
        return {
            "ticker": self.ticker,
            "city": self.city,
            "ecmwf_frac_in": _f(self.ecmwf_frac_in),
            "mixture_frac_in": _f(self.mixture_frac_in),
            "spread_weighted_frac_in": _f(self.spread_weighted_frac_in),
            "frac_in_model_std": _f(self.frac_in_model_std),
            "n_models": self.n_models,
            "R": _f(self.R),
            "yes_price": _f(self.yes_price),
            "mixture_edge_no": _f(self.mixture_edge_no),
            "passes_ecmwf": self.passes_ecmwf_threshold,
            "passes_mixture": self.passes_mixture_threshold,
            "passes_disagreement": self.passes_disagreement,
            "actionable": self.is_actionable,
        }
