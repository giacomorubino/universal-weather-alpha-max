"""frac_in V3 scorer — the production scoring function.

Score = frac_in = fraction of ensemble members inside the contract bracket.
This is a ZERO-PARAMETER score: no fitting, no training, no look-ahead.

IMPORTANT: frac_in is an overconfidence indicator, NOT a calibrated
probability. Due to systematic ECMWF ensemble underdispersion (ensemble
spread ~0.5-1.0°F std vs real forecast error ~2-4°F) combined with
narrow 2°F Kalshi bracket geometry, high frac_in signals that the
ensemble is overconfident in bracket membership — the bracket is less
likely to settle YES than raw member fraction implies.

The daemon strategy (frac_in >= 0.50, YES < 30c, buy NO) works because:
  1. Underdispersion: ensemble spread is too tight vs real forecast error
  2. Narrow brackets: 2°F brackets amplify underdispersion into large
     errors in bracket membership frequency
  3. Outcome-space compression: a crowded central bracket is not a high-
     probability winner when true uncertainty is much wider
  4. Market microstructure: the market misprices contracts whose ensemble
     geometry has this particular shape

Higher score → more ensemble concentration → stronger overconfidence
signal → better NO trade.
"""
from __future__ import annotations

from dataclasses import dataclass

from uwam.features.geometry import GeometryFeatures


@dataclass
class ScoredCandidate:
    """One scored NO trade candidate."""
    contract_id: str
    city: str
    event_date: str
    market_type: str
    yes_price: float
    no_price: float
    threshold_low: float
    threshold_high: float
    is_lower_tail: bool

    # Score
    score: float
    score_name: str = "frac_in"

    # Geometry features (full audit trail)
    features: GeometryFeatures | None = None


class FracInScorer:
    """Production scorer: rank NO contracts by frac_in."""

    def score(self, features: GeometryFeatures) -> float:
        """Compute the frac_in score. Higher = better NO trade."""
        return features.frac_in

    def score_candidate(
        self,
        contract_id: str,
        city: str,
        event_date: str,
        market_type: str,
        yes_price: float,
        threshold_low: float,
        threshold_high: float,
        is_lower_tail: bool,
        features: GeometryFeatures,
    ) -> ScoredCandidate:
        """Score one candidate and return full audit record."""
        return ScoredCandidate(
            contract_id=contract_id,
            city=city,
            event_date=event_date,
            market_type=market_type,
            yes_price=yes_price,
            no_price=1.0 - yes_price,
            threshold_low=threshold_low,
            threshold_high=threshold_high,
            is_lower_tail=is_lower_tail,
            score=self.score(features),
            score_name="frac_in",
            features=features,
        )
