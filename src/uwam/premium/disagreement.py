"""Multi-model disagreement diagnostics.

Computes cross-model uncertainty decomposition following the law of
total variance:

    V_total = W + D²

where:
    W = sum_k w_k * sigma_k²     (within-model variance)
    D² = sum_k w_k * (mu_k - mu_bar)²  (between-model variance)
    R = sqrt(D²) / sqrt(W)        (disagreement ratio)

When R is large, uncertainty is dominated by model disagreement,
not ensemble spread inside any one model. This is the condition
where single-model frac_in is most dangerous.

All model weights start equal for Phase 2 diagnostics.
Walk-forward weight estimation is Phase 4.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from uwam.features.geometry import compute_geometry_features, GeometryFeatures
from uwam.premium.fetcher import MultiModelResult, ModelFetchResult

logger = logging.getLogger(__name__)


@dataclass
class ModelContractView:
    """One model's view of one contract."""
    model_id: str
    mu: float           # model mean Tmax (°F)
    sigma: float        # model ensemble std (°F)
    frac_in: float      # model-level frac_in
    frac_above: float
    frac_below: float
    n_members: int
    weight: float = 1.0  # model weight (equal in Phase 2)

    @property
    def is_valid(self) -> bool:
        return np.isfinite(self.mu) and np.isfinite(self.sigma) and self.n_members >= 5


@dataclass
class DisagreementMetrics:
    """Cross-model disagreement diagnostics for one contract.

    These metrics quantify whether the edge is robust across models
    or fragile (dependent on which model you trust).
    """
    # ── Contract identity ──
    ticker: str
    city: str
    target_date: str
    threshold_low: float
    threshold_high: float

    # ── Model views ──
    model_views: list[ModelContractView] = field(default_factory=list)
    n_models: int = 0

    # ── Weighted consensus ──
    mu_bar: float = np.nan        # weighted mean of model means
    W: float = np.nan             # within-model variance
    D_sq: float = np.nan          # between-model variance (D²)
    V_total: float = np.nan       # total variance = W + D²

    # ── Key diagnostics ──
    R: float = np.nan             # disagreement ratio = sqrt(D²)/sqrt(W)
    max_min_spread: float = np.nan  # max(mu_k) - min(mu_k)
    frac_in_std: float = np.nan     # std of frac_in across models
    frac_in_range: float = np.nan   # max(frac_in_k) - min(frac_in_k)
    frac_in_min: float = np.nan     # min frac_in across models
    frac_in_max: float = np.nan     # max frac_in across models
    frac_in_consensus: float = np.nan  # weighted mean of frac_in

    # ── Gating decisions ──
    mean_gate_triggered: bool = False   # |max mu - min mu| > threshold
    R_gate_triggered: bool = False      # R > threshold
    frac_in_gate_triggered: bool = False  # std(frac_in) > threshold

    # ── Gate thresholds used ──
    mean_gate_threshold: float = 4.0    # °F
    R_gate_threshold: float = 1.5
    frac_in_gate_threshold: float = 0.15

    def to_dict(self) -> dict:
        """Serializable representation."""
        def _f(v: float) -> float | None:
            return round(float(v), 4) if np.isfinite(v) else None

        return {
            "ticker": self.ticker,
            "city": self.city,
            "target_date": self.target_date,
            "threshold_low": self.threshold_low,
            "threshold_high": self.threshold_high,
            "n_models": self.n_models,
            "mu_bar": _f(self.mu_bar),
            "W": _f(self.W),
            "D_sq": _f(self.D_sq),
            "V_total": _f(self.V_total),
            "R": _f(self.R),
            "max_min_spread": _f(self.max_min_spread),
            "frac_in_std": _f(self.frac_in_std),
            "frac_in_range": _f(self.frac_in_range),
            "frac_in_min": _f(self.frac_in_min),
            "frac_in_max": _f(self.frac_in_max),
            "frac_in_consensus": _f(self.frac_in_consensus),
            "mean_gate_triggered": bool(self.mean_gate_triggered),
            "R_gate_triggered": bool(self.R_gate_triggered),
            "frac_in_gate_triggered": bool(self.frac_in_gate_triggered),
            "model_views": [
                {
                    "model_id": mv.model_id,
                    "mu": _f(mv.mu),
                    "sigma": _f(mv.sigma),
                    "frac_in": _f(mv.frac_in),
                    "n_members": int(mv.n_members),
                    "weight": _f(mv.weight),
                }
                for mv in self.model_views
            ],
        }


def compute_model_contract_view(
    model_result: ModelFetchResult,
    threshold_low: float,
    threshold_high: float,
    market_type: str = "B",
    is_lower_tail: bool = False,
    weight: float = 1.0,
) -> ModelContractView | None:
    """Compute one model's view of one contract.

    Takes the model's member Tmax array and computes geometry features
    for the given bracket, then packages into a ModelContractView.
    """
    if not model_result.success or model_result.member_tmax is None:
        return None

    members = model_result.member_tmax
    features = compute_geometry_features(
        members, threshold_low, threshold_high, market_type, is_lower_tail,
    )
    if features is None:
        return None

    return ModelContractView(
        model_id=model_result.model_id,
        mu=features.ens_mean,
        sigma=features.ens_std,
        frac_in=features.frac_in,
        frac_above=features.frac_above,
        frac_below=features.frac_below,
        n_members=features.n_members,
        weight=weight,
    )


def compute_disagreement(
    multi_result: MultiModelResult,
    ticker: str,
    threshold_low: float,
    threshold_high: float,
    market_type: str = "B",
    is_lower_tail: bool = False,
    model_weights: dict[str, float] | None = None,
    mean_gate_threshold: float = 4.0,
    R_gate_threshold: float = 1.5,
    frac_in_gate_threshold: float = 0.15,
) -> DisagreementMetrics:
    """Compute cross-model disagreement metrics for one contract.

    This is the core Phase 2 computation. For each model that successfully
    returned data, computes geometry features, then aggregates into
    between-model and within-model variance decomposition.

    Args:
        multi_result: MultiModelResult from fetch_multi_model().
        ticker: Contract ticker.
        threshold_low, threshold_high: Bracket thresholds (°F).
        market_type: "B" for bracket.
        is_lower_tail: Whether this is a lower tail contract.
        model_weights: {model_id: weight}. Defaults to equal weights.
        mean_gate_threshold: Max allowed |max_mu - min_mu| in °F.
        R_gate_threshold: Max allowed R (disagreement ratio).
        frac_in_gate_threshold: Max allowed std(frac_in) across models.

    Returns:
        DisagreementMetrics with full diagnostics.
    """
    metrics = DisagreementMetrics(
        ticker=ticker,
        city=multi_result.city,
        target_date=multi_result.target_date,
        threshold_low=threshold_low,
        threshold_high=threshold_high,
        mean_gate_threshold=mean_gate_threshold,
        R_gate_threshold=R_gate_threshold,
        frac_in_gate_threshold=frac_in_gate_threshold,
    )

    # Build model views
    views = []
    for model_id, fetch_result in multi_result.results.items():
        w = model_weights.get(model_id, 1.0) if model_weights else 1.0
        view = compute_model_contract_view(
            fetch_result, threshold_low, threshold_high,
            market_type, is_lower_tail, weight=w,
        )
        if view and view.is_valid:
            views.append(view)

    metrics.model_views = views
    metrics.n_models = len(views)

    if len(views) < 2:
        # Cannot compute disagreement with fewer than 2 models
        if len(views) == 1:
            v = views[0]
            metrics.mu_bar = v.mu
            metrics.frac_in_consensus = v.frac_in
            metrics.frac_in_min = v.frac_in
            metrics.frac_in_max = v.frac_in
        return metrics

    # ── Normalize weights ──
    total_w = sum(v.weight for v in views)
    for v in views:
        v.weight = v.weight / total_w

    # ── Weighted mean of model means ──
    mu_bar = sum(v.weight * v.mu for v in views)
    metrics.mu_bar = mu_bar

    # ── Within-model variance: W = sum_k w_k * sigma_k² ──
    W = sum(v.weight * v.sigma ** 2 for v in views)
    metrics.W = W

    # ── Between-model variance: D² = sum_k w_k * (mu_k - mu_bar)² ──
    D_sq = sum(v.weight * (v.mu - mu_bar) ** 2 for v in views)
    metrics.D_sq = D_sq

    # ── Total variance: V_total = W + D² ──
    metrics.V_total = W + D_sq

    # ── Disagreement ratio: R = sqrt(D²) / sqrt(W) ──
    if W > 0:
        metrics.R = np.sqrt(D_sq) / np.sqrt(W)
    else:
        metrics.R = np.inf if D_sq > 0 else 0.0

    # ── Max-min spread ──
    mus = [v.mu for v in views]
    metrics.max_min_spread = max(mus) - min(mus)

    # ── frac_in dispersion ──
    frac_ins = [v.frac_in for v in views]
    metrics.frac_in_std = float(np.std(frac_ins))
    metrics.frac_in_range = max(frac_ins) - min(frac_ins)
    metrics.frac_in_min = min(frac_ins)
    metrics.frac_in_max = max(frac_ins)
    metrics.frac_in_consensus = sum(v.weight * v.frac_in for v in views)

    # ── Gating decisions ──
    metrics.mean_gate_triggered = metrics.max_min_spread > mean_gate_threshold
    metrics.R_gate_triggered = metrics.R > R_gate_threshold
    metrics.frac_in_gate_triggered = metrics.frac_in_std > frac_in_gate_threshold

    return metrics


def should_veto_trade(
    metrics: DisagreementMetrics,
    require_all_gates: bool = False,
) -> tuple[bool, str]:
    """Determine whether disagreement should veto a trade.

    Gate hierarchy (not all gates are equal):

      Tier 1 — HARD VETO (either alone is sufficient):
        - Mean disagreement gate: model means differ by >threshold °F.
          This is the strongest signal — the forecast center itself
          is unstable. If models can't agree on the mean, frac_in
          from any single model is unreliable.
        - R gate: between-model variance dominates within-model.
          The uncertainty is structural, not just ensemble noise.

      Tier 2 — SOFT FLAG (haircut, not standalone veto):
        - frac_in dispersion: models disagree on bracket concentration.
          This is often a CONSEQUENCE of different ensemble spreads
          (e.g. ECMWF tight, GFS wide) rather than a sign of forecast
          instability. Austin is the canonical example: means agree
          within 1.9°F, but frac_in ranges from 0.30 to 0.70 because
          of ECMWF underdispersion — which is our entire trading thesis.

          frac_in dispersion only vetoes when COMBINED with a Tier 1
          gate (mean or R disagreement).

    Returns:
        (should_veto, reason)
    """
    if metrics.n_models < 2:
        return False, "insufficient_models_for_disagreement"

    # ── Tier 1: Hard gates (either alone vetoes) ──
    tier1_gates = []
    if metrics.mean_gate_triggered:
        tier1_gates.append(
            f"mean_spread={metrics.max_min_spread:.1f}F>{metrics.mean_gate_threshold}F"
        )
    if metrics.R_gate_triggered:
        tier1_gates.append(f"R={metrics.R:.2f}>{metrics.R_gate_threshold}")

    # ── Tier 2: Soft gate (only vetoes with Tier 1 support) ──
    tier2_gates = []
    if metrics.frac_in_gate_triggered:
        tier2_gates.append(
            f"frac_in_std={metrics.frac_in_std:.3f}>{metrics.frac_in_gate_threshold}"
        )

    # ── Decision logic ──
    all_details = tier1_gates + [f"(soft){g}" for g in tier2_gates]

    if not tier1_gates and not tier2_gates:
        return False, "all_gates_clear"

    if require_all_gates:
        # Legacy mode: require all three
        all_triggered = (metrics.mean_gate_triggered
                         and metrics.R_gate_triggered
                         and metrics.frac_in_gate_triggered)
        if all_triggered:
            return True, "all_gates: " + "; ".join(all_details)
        return False, "partial_gates: " + "; ".join(all_details)

    # Hierarchical mode (default):
    # Tier 1 alone vetoes
    if tier1_gates:
        return True, "veto_tier1: " + "; ".join(all_details)

    # Tier 2 alone does NOT veto — it's a caution/haircut signal
    return False, "caution_only: " + "; ".join(all_details)


def compute_size_haircut(
    metrics: DisagreementMetrics,
    base_size: int,
    max_haircut_pct: float = 0.75,
) -> tuple[int, float, str]:
    """Compute a disagreement-based size reduction (softer than veto).

    Reduces position size proportionally to disagreement severity.
    This is an alternative to binary veto — allows trading with
    reduced conviction when models partially disagree.

    Args:
        metrics: DisagreementMetrics for the contract.
        base_size: Base position size (number of contracts).
        max_haircut_pct: Maximum reduction (0.75 = reduce by up to 75%).

    Returns:
        (adjusted_size, haircut_fraction, reason)
    """
    if metrics.n_models < 2 or not np.isfinite(metrics.R):
        return base_size, 0.0, "no_disagreement_data"

    # Haircut based on R (disagreement ratio)
    # R < 0.5 → no haircut
    # R = 1.0 → 25% haircut
    # R = 2.0 → 50% haircut
    # R >= 3.0 → max_haircut_pct
    if metrics.R < 0.5:
        haircut = 0.0
        reason = f"R={metrics.R:.2f}<0.5_no_haircut"
    elif metrics.R >= 3.0:
        haircut = max_haircut_pct
        reason = f"R={metrics.R:.2f}>=3.0_max_haircut"
    else:
        # Linear interpolation: R in [0.5, 3.0] → haircut in [0, max_haircut_pct]
        haircut = max_haircut_pct * (metrics.R - 0.5) / 2.5
        reason = f"R={metrics.R:.2f}_proportional_haircut"

    adjusted = max(1, int(base_size * (1.0 - haircut)))
    return adjusted, haircut, reason


@dataclass
class CityDisagreementSummary:
    """Disagreement summary for all contracts in one city-date."""
    city: str
    target_date: str
    n_models: int
    model_means: dict[str, float]
    model_stds: dict[str, float]
    mu_bar: float
    max_min_spread: float
    W: float
    D_sq: float
    R: float
    contracts: list[DisagreementMetrics] = field(default_factory=list)

    @property
    def any_gate_triggered(self) -> bool:
        return any(
            m.mean_gate_triggered or m.R_gate_triggered or m.frac_in_gate_triggered
            for m in self.contracts
        )


def compute_city_disagreement(
    multi_result: MultiModelResult,
) -> CityDisagreementSummary:
    """Compute city-level disagreement (not contract-specific).

    This gives a quick read on whether the models agree on the
    city's temperature, independent of any specific bracket.
    """
    means = multi_result.model_means
    stds = multi_result.model_stds

    n = len(means)
    if n < 2:
        return CityDisagreementSummary(
            city=multi_result.city,
            target_date=multi_result.target_date,
            n_models=n,
            model_means=means,
            model_stds=stds,
            mu_bar=list(means.values())[0] if means else np.nan,
            max_min_spread=0.0,
            W=list(stds.values())[0] ** 2 if stds else np.nan,
            D_sq=0.0,
            R=0.0,
        )

    # Equal weights
    w = 1.0 / n
    mu_bar = sum(means.values()) * w
    W = sum(s ** 2 for s in stds.values()) * w
    D_sq = sum((m - mu_bar) ** 2 for m in means.values()) * w
    R = np.sqrt(D_sq) / np.sqrt(W) if W > 0 else (np.inf if D_sq > 0 else 0.0)

    mus = list(means.values())

    return CityDisagreementSummary(
        city=multi_result.city,
        target_date=multi_result.target_date,
        n_models=n,
        model_means=means,
        model_stds=stds,
        mu_bar=mu_bar,
        max_min_spread=max(mus) - min(mus),
        W=W,
        D_sq=D_sq,
        R=float(R),
    )
