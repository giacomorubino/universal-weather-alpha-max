"""Revaluation engine — compute fresh valuation for held positions.

For each held position, produces a RevaluationSnapshot combining:
  A. Forecast refresh (re-fetch ensemble, re-compute geometry)
  B. Observation input (same-day: current temp, running max)
  C. Market input (current executable quote)
  D. Staleness classification
  E. Edge deterioration metrics

This module is the core of active management — it tells the policy engine
what the world looks like NOW for each position.
"""
from __future__ import annotations

import logging
from datetime import date, datetime
from zoneinfo import ZoneInfo

import numpy as np

from uwam.positions.models import (
    RevaluationSnapshot,
    PositionCategory,
    StalenessClass,
)
from uwam.positions.store import ActivePosition
from uwam.features.geometry import compute_geometry_features
from uwam.active.staleness import (
    classify_overall_staleness,
    StalenessConfig,
    DEFAULT_STALENESS_CONFIG,
)
from uwam.active.observation_override import (
    ObservationState,
    compute_bracket_danger,
)
from uwam.risk.sizing import kalshi_fee

logger = logging.getLogger(__name__)


def revalue_position(
    position: ActivePosition,
    current_members: np.ndarray | None,
    current_quote: dict | None,
    observation: ObservationState | None,
    forecast_age_hours: float | None,
    forecast_vintage: str = "",
    reval_cycle_id: str = "",
    staleness_config: StalenessConfig = DEFAULT_STALENESS_CONFIG,
    scored_universe: list[dict] | None = None,
) -> RevaluationSnapshot:
    """Compute fresh revaluation for one held position.

    Args:
        position: Active position to revalue.
        current_members: Fresh ensemble member array (51,) or None if unavailable.
        current_quote: Dict with keys: yes_bid, yes_ask (cents) or None.
        observation: Current weather observations (same-day only) or None.
        forecast_age_hours: Hours since forecast was issued.
        forecast_vintage: "12z" or "00z".
        reval_cycle_id: ID of the revaluation cycle.
        staleness_config: Freshness thresholds.
        scored_universe: If available, list of dicts with 'ticker' and 'score'
                         for rank computation.

    Returns:
        RevaluationSnapshot with all fields populated.
    """
    entry = position.entry
    now_utc = datetime.now(ZoneInfo("UTC"))
    reval = RevaluationSnapshot(
        position_id=entry.position_id,
        ticker=entry.ticker,
        reval_ts_utc=now_utc.isoformat(),
        reval_cycle_id=reval_cycle_id,
        forecast_vintage=forecast_vintage,
        forecast_age_hours=forecast_age_hours,
    )

    # ── A. Forecast refresh: re-compute geometry ──
    if current_members is not None:
        valid = current_members[np.isfinite(current_members)]
        if len(valid) >= 5:
            features = compute_geometry_features(
                current_members,
                entry.threshold_low,
                entry.threshold_high,
                entry.market_type,
                is_lower_tail=False,
            )
            if features is not None:
                reval.current_frac_in = features.frac_in
                reval.current_frac_above = features.frac_above
                reval.current_frac_below = features.frac_below
                reval.current_ens_mean = features.ens_mean
                reval.current_ens_std = features.ens_std
                reval.current_n_members = features.n_members
                reval.current_score = features.frac_in
                reval.has_fresh_forecast = True

    # ── B. Market input: current executable quote ──
    if current_quote is not None:
        yb = current_quote.get("yes_bid")  # cents
        ya = current_quote.get("yes_ask")  # cents
        if yb is not None:
            reval.current_yes_bid = yb
            reval.current_no_ask = 100 - yb  # what we'd pay to enter now
        if ya is not None:
            reval.current_yes_ask = ya
            reval.current_no_bid = 100 - ya  # what we'd get if we sold
        if yb is not None and ya is not None:
            reval.current_spread_cents = ya - yb

        # Executable prices (0-1 scale)
        if reval.current_no_bid is not None:
            reval.current_executable_no_bid = reval.current_no_bid / 100.0
        if reval.current_no_ask is not None:
            reval.current_executable_no_ask = reval.current_no_ask / 100.0

        reval.quote_age_seconds = current_quote.get("age_seconds", 0.0)
        reval.has_fresh_quote = reval.quote_age_seconds < staleness_config.quote_fresh_seconds

    # ── C. Observation input (same-day only) ──
    if observation is not None:
        reval.current_temp_f = observation.current_temp_f
        reval.running_max_f = observation.running_max_f
        reval.observation_ts_utc = observation.observation_ts_utc
        reval.temp_trend_slope = observation.temp_slope_f_per_hour
        reval.hours_remaining = observation.hours_remaining
        reval.has_fresh_observation = True

        # Observation danger score
        if entry.market_type == "B":
            danger = compute_bracket_danger(
                observation, entry.threshold_low, entry.threshold_high,
            )
            reval.observation_danger_score = danger.danger_score
            reval.observation_contradiction = danger.contradiction

    # ── D. Staleness classification ──
    obs_age_min = None
    if observation is not None and observation.observation_ts_utc:
        try:
            obs_ts = datetime.fromisoformat(observation.observation_ts_utc)
            obs_age_min = (now_utc - obs_ts).total_seconds() / 60.0
        except (ValueError, TypeError):
            pass

    fc, oc, qc, overall = classify_overall_staleness(
        forecast_age_hours=forecast_age_hours,
        observation_age_minutes=obs_age_min,
        quote_age_seconds=reval.quote_age_seconds if reval.quote_age_seconds else None,
        position_category=entry.position_category,
        config=staleness_config,
    )
    reval.forecast_staleness = fc.value
    reval.observation_staleness = oc.value
    reval.quote_staleness = qc.value
    reval.overall_staleness = overall.value

    # ── E. Edge deterioration from entry ──
    # We compute a proxy EV: for NO position,
    #   entry_ev_proxy = (1 - entry_yes_price) - entry_no_price = 0 for fair contracts
    #   But our real edge is: high frac_in → P(NO wins) ≈ 85-92% while
    #   we pay no_price (70-97c). So EV = P(NO) * 1 - no_price - fees.
    #
    # Since we don't have calibrated P(NO), we use frac_in as an edge proxy.
    # Deterioration = current_frac_in - entry_frac_in
    # Combined with price: if executable no_bid < entry_price, we're underwater.

    if reval.current_score is not None and entry.entry_score > 0:
        # Score-based deterioration
        reval.edge_deterioration_abs = reval.current_score - entry.entry_score
        reval.edge_deterioration_pct = (
            (reval.current_score / entry.entry_score) - 1.0
            if entry.entry_score != 0 else None
        )

    # ── F. Rank in current universe ──
    if scored_universe is not None:
        # scored_universe is list of {'ticker': str, 'score': float} sorted desc
        for i, item in enumerate(scored_universe):
            if item["ticker"] == entry.ticker:
                reval.current_rank = i + 1
                break
        reval.universe_size = len(scored_universe)

    # ── G. Time to settlement ──
    if entry.event_date:
        try:
            settle_date = date.fromisoformat(entry.event_date)
            # Approximate: settlement at midnight LST next day
            # For simplicity, use 24h from midnight UTC of settlement date
            settle_approx = datetime(
                settle_date.year, settle_date.month, settle_date.day,
                tzinfo=ZoneInfo("UTC"),
            )
            # Add ~18h (settlement windows close around 6 PM LST next day)
            from datetime import timedelta
            settle_approx = settle_approx + timedelta(hours=18)
            reval.time_to_settlement_hours = max(
                0.0,
                (settle_approx - now_utc).total_seconds() / 3600.0,
            )
        except (ValueError, TypeError):
            pass

    return reval
