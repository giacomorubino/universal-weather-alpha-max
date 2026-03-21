"""Candidate selection — filter, rank, and select top-k NO trades."""
from __future__ import annotations

import logging

from uwam.config.strategy import StrategyConfig
from uwam.signals.scorer import ScoredCandidate

logger = logging.getLogger(__name__)


class CandidateSelector:
    """Filter and rank scored candidates according to strategy config."""

    def __init__(self, config: StrategyConfig):
        self.config = config

    def select(self, candidates: list[ScoredCandidate]) -> list[ScoredCandidate]:
        """Apply all filters and return top-k ranked candidates."""
        filtered = []
        rejections = []

        for c in candidates:
            reason = self._check_eligibility(c)
            if reason:
                rejections.append((c, reason))
                continue
            filtered.append(c)

        if rejections:
            logger.info("Selector: %d rejected (%s)",
                        len(rejections),
                        ", ".join(f"{r[1]}" for r in rejections[:5]))

        # Rank by score (higher = better)
        ranked = sorted(filtered, key=lambda c: c.score, reverse=True)

        # Top-k
        selected = ranked[:self.config.top_k]

        return selected

    def _check_eligibility(self, c: ScoredCandidate) -> str | None:
        """Return rejection reason, or None if eligible."""
        cfg = self.config

        # Contract type (B-only for V1)
        if c.market_type not in cfg.contract_types:
            return f"contract_type_excluded:{c.market_type}"

        # City whitelist
        if cfg.city_whitelist and c.city not in cfg.city_whitelist:
            return f"city_not_whitelisted:{c.city}"

        # City blacklist
        if c.city in cfg.city_blacklist:
            return f"city_blacklisted:{c.city}"

        # Price bounds
        if c.yes_price < cfg.min_yes_price:
            return f"yes_price_too_low:{c.yes_price:.2f}"
        if c.yes_price > cfg.max_yes_price:
            return f"yes_price_too_high:{c.yes_price:.2f}"

        # Score threshold
        if c.score < cfg.min_score_threshold:
            return f"score_below_threshold:{c.score:.4f}"

        return None
