"""Tests for the active management system.

Covers:
  - Position snapshot serialization
  - PM→AM reconciliation classification
  - Revaluation formula correctness
  - Staleness classification
  - Policy decisions
  - Observation override edge cases
  - Reduction/exit logic
  - Market stops
  - Integration: PM weakens → auto-exit
  - Integration: same-day danger → reduce/exit
  - Integration: stale position → downgrade
"""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from zoneinfo import ZoneInfo

from uwam.positions.models import (
    EntrySnapshot,
    RevaluationSnapshot,
    PositionDecision,
    PositionAction,
    PositionState,
    PositionCategory,
    WindowSource,
    StalenessClass,
    PositionLifecycleEvent,
    SCHEMA_VERSION,
)
from uwam.positions.store import PositionStore, ActivePosition
from uwam.active.staleness import (
    classify_forecast_staleness,
    classify_observation_staleness,
    classify_quote_staleness,
    classify_overall_staleness,
    combine_staleness,
    StalenessConfig,
    DEFAULT_STALENESS_CONFIG,
)
from uwam.active.observation_override import (
    ObservationState,
    DangerAssessment,
    compute_bracket_danger,
)
from uwam.active.policy import (
    evaluate_position,
    PolicyConfig,
    DEFAULT_POLICY_CONFIG,
)
from uwam.active.reconcile_pm_am import (
    classify_pm_position,
    ReconciliationResult,
)
from uwam.active.market_stops import (
    evaluate_market_stops,
    MarketStopConfig,
    DEFAULT_MARKET_STOP_CONFIG,
)
from uwam.active.revalue import revalue_position


# ── Fixtures ──

def _make_entry(
    ticker="KXHIGHCHI-26MAR14-B55.5",
    city="Chicago",
    event_date="2026-03-14",
    frac_in=0.65,
    no_price_cents=72,
    n_contracts=10,
    window="primary_pm",
    category="next_day",
    entry_age_minutes=60,
) -> EntrySnapshot:
    # Default entry is 60 minutes ago (past min_hold_period of 30 min)
    entry_ts = datetime.now(ZoneInfo("UTC")) - timedelta(minutes=entry_age_minutes)
    return EntrySnapshot(
        position_id=EntrySnapshot.create_id(),
        ticker=ticker,
        city=city,
        event_date=event_date,
        side="no",
        market_type="B",
        threshold_low=55.0,
        threshold_high=56.0,
        entry_ts_utc=entry_ts.isoformat(),
        entry_cycle_id="test-cycle-001",
        window_source=window,
        position_category=category,
        entry_no_bid=no_price_cents - 2,
        entry_no_ask=no_price_cents,
        entry_yes_bid=100 - no_price_cents,
        entry_yes_ask=100 - no_price_cents + 2,
        entry_spread_cents=2,
        entry_count=n_contracts,
        entry_limit_price_cents=no_price_cents,
        entry_cost_dollars=n_contracts * no_price_cents / 100.0,
        entry_fee_dollars=0.12,
        entry_score=frac_in,
        entry_score_name="frac_in",
        entry_frac_in=frac_in,
        entry_frac_above=0.10,
        entry_frac_below=0.25,
        entry_ens_mean=55.5,
        entry_ens_std=0.8,
        entry_n_members=51,
        entry_no_price=no_price_cents / 100.0,
        entry_yes_price=(100 - no_price_cents) / 100.0,
        strategy_name="daemon_frac_in_v3",
        strategy_version="1.0.0",
        deployment_mode="shadow",
        forecast_vintage="12z",
    )


def _make_active_position(**kwargs) -> ActivePosition:
    entry = _make_entry(**kwargs)
    return ActivePosition(
        entry=entry,
        state=PositionState.OPEN_FRESH,
        current_count=entry.entry_count,
    )


def _make_reval(
    position: ActivePosition,
    current_frac_in: float | None = 0.60,
    current_no_bid: int | None = 70,
    current_no_ask: int | None = 73,
    forecast_age_hours: float = 10.0,
    observation_danger: float | None = None,
    observation_contradiction: bool = False,
    overall_staleness: str = "FRESH",
) -> RevaluationSnapshot:
    reval = RevaluationSnapshot(
        position_id=position.entry.position_id,
        ticker=position.entry.ticker,
        reval_ts_utc=datetime.now(ZoneInfo("UTC")).isoformat(),
        reval_cycle_id="reval-001",
        current_no_bid=current_no_bid,
        current_no_ask=current_no_ask,
        current_yes_bid=100 - current_no_ask if current_no_ask else None,
        current_yes_ask=100 - current_no_bid if current_no_bid else None,
        current_spread_cents=(current_no_ask - current_no_bid)
            if current_no_ask and current_no_bid else None,
        current_frac_in=current_frac_in,
        current_score=current_frac_in,
        forecast_age_hours=forecast_age_hours,
        has_fresh_forecast=current_frac_in is not None,
        has_fresh_quote=current_no_bid is not None,
        observation_danger_score=observation_danger,
        observation_contradiction=observation_contradiction,
        overall_staleness=overall_staleness,
    )
    # Compute deterioration
    if current_frac_in is not None and position.entry.entry_score > 0:
        reval.edge_deterioration_abs = current_frac_in - position.entry.entry_score
        reval.edge_deterioration_pct = (current_frac_in / position.entry.entry_score) - 1.0
    return reval


# ════════════════════════════════════════════════════════════════
# Phase 1: Position Model Tests
# ════════════════════════════════════════════════════════════════

class TestEntrySnapshot:
    def test_serialization_roundtrip(self):
        entry = _make_entry()
        d = entry.to_dict()
        restored = EntrySnapshot.from_dict(d)
        assert restored.ticker == entry.ticker
        assert restored.entry_frac_in == entry.entry_frac_in
        assert restored.position_id == entry.position_id
        assert restored.schema_version == SCHEMA_VERSION

    def test_immutable(self):
        entry = _make_entry()
        with pytest.raises(AttributeError):
            entry.ticker = "MODIFIED"  # type: ignore

    def test_json_serializable(self):
        entry = _make_entry()
        json_str = json.dumps(entry.to_dict(), default=str)
        parsed = json.loads(json_str)
        assert parsed["ticker"] == entry.ticker

    def test_create_id_unique(self):
        ids = {EntrySnapshot.create_id() for _ in range(100)}
        assert len(ids) == 100


class TestRevaluationSnapshot:
    def test_serialization_roundtrip(self):
        pos = _make_active_position()
        reval = _make_reval(pos)
        d = reval.to_dict()
        restored = RevaluationSnapshot.from_dict(d)
        assert restored.ticker == reval.ticker
        assert restored.current_frac_in == reval.current_frac_in

    def test_edge_deterioration_computed(self):
        pos = _make_active_position(frac_in=0.70)
        reval = _make_reval(pos, current_frac_in=0.50)
        assert reval.edge_deterioration_abs == pytest.approx(-0.20, abs=0.001)

    def test_no_frac_in_means_no_deterioration(self):
        pos = _make_active_position()
        reval = _make_reval(pos, current_frac_in=None)
        assert reval.edge_deterioration_abs is None


# ════════════════════════════════════════════════════════════════
# Phase 5: Staleness Tests
# ════════════════════════════════════════════════════════════════

class TestStaleness:
    def test_forecast_fresh_next_day(self):
        result = classify_forecast_staleness(10.0, "next_day")
        assert result == StalenessClass.FRESH

    def test_forecast_stale_same_day(self):
        result = classify_forecast_staleness(12.0, "same_day")
        assert result == StalenessClass.STALE

    def test_forecast_untrustworthy_same_day(self):
        result = classify_forecast_staleness(20.0, "same_day")
        assert result == StalenessClass.UNTRUSTWORTHY

    def test_forecast_none_is_untrustworthy(self):
        result = classify_forecast_staleness(None, "same_day")
        assert result == StalenessClass.UNTRUSTWORTHY

    def test_observation_fresh(self):
        result = classify_observation_staleness(15.0)
        assert result == StalenessClass.FRESH

    def test_observation_stale(self):
        result = classify_observation_staleness(150.0)
        assert result == StalenessClass.UNTRUSTWORTHY

    def test_quote_fresh(self):
        result = classify_quote_staleness(30.0)
        assert result == StalenessClass.FRESH

    def test_quote_stale(self):
        result = classify_quote_staleness(500.0)
        assert result == StalenessClass.STALE

    def test_combine_worst_wins(self):
        result = combine_staleness(
            StalenessClass.FRESH, StalenessClass.STALE, StalenessClass.AGING
        )
        assert result == StalenessClass.STALE

    def test_overall_same_day_uses_observation(self):
        fc, oc, qc, overall = classify_overall_staleness(
            forecast_age_hours=5.0,
            observation_age_minutes=150.0,  # > 120 = untrustworthy
            quote_age_seconds=30.0,
            position_category="same_day",
        )
        assert oc == StalenessClass.UNTRUSTWORTHY
        assert overall == StalenessClass.UNTRUSTWORTHY

    def test_overall_next_day_ignores_observation(self):
        fc, oc, qc, overall = classify_overall_staleness(
            forecast_age_hours=10.0,
            observation_age_minutes=None,
            quote_age_seconds=30.0,
            position_category="next_day",
        )
        assert oc == StalenessClass.FRESH  # ignored for next-day
        assert overall == StalenessClass.FRESH


# ════════════════════════════════════════════════════════════════
# Phase 4: Observation Override Tests
# ════════════════════════════════════════════════════════════════

class TestObservationOverride:
    def test_no_data_returns_zero_danger(self):
        obs = ObservationState(city="Chicago")
        danger = compute_bracket_danger(obs, 55.0, 56.0)
        assert danger.danger_score == 0.0
        assert not danger.contradiction

    def test_running_max_inside_bracket_high_danger(self):
        obs = ObservationState(
            city="Chicago",
            running_max_f=55.5,  # inside [54.5, 56.5)
            current_temp_f=54.0,
            hours_remaining=3.0,
        )
        danger = compute_bracket_danger(obs, 55.0, 56.0)
        assert danger.danger_score >= 0.4
        assert danger.components["running_max_inside"] == 1.0

    def test_running_max_far_below_bracket_low_danger(self):
        obs = ObservationState(
            city="Chicago",
            running_max_f=48.0,  # far below [54.5, 56.5)
            current_temp_f=47.0,
            hours_remaining=6.0,
        )
        danger = compute_bracket_danger(obs, 55.0, 56.0)
        assert danger.danger_score < 0.3

    def test_running_max_above_bracket_safe(self):
        obs = ObservationState(
            city="Chicago",
            running_max_f=60.0,  # above [54.5, 56.5) → bracket missed
            current_temp_f=58.0,
            hours_remaining=2.0,
        )
        danger = compute_bracket_danger(obs, 55.0, 56.0)
        assert danger.components["running_max_inside"] == 0.0

    def test_warming_towards_bracket(self):
        obs = ObservationState(
            city="Chicago",
            running_max_f=53.0,
            current_temp_f=53.0,
            temp_slope_f_per_hour=2.0,  # warming fast
            hours_remaining=4.0,
        )
        danger = compute_bracket_danger(obs, 55.0, 56.0)
        assert danger.components["warming_risk"] > 0.0

    def test_late_day_low_time_pressure(self):
        obs = ObservationState(
            city="Chicago",
            running_max_f=53.0,
            current_temp_f=50.0,
            hours_remaining=0.5,  # almost done
        )
        danger = compute_bracket_danger(obs, 55.0, 56.0)
        assert danger.components["time_factor"] <= 0.3


# ════════════════════════════════════════════════════════════════
# Phase 6: Policy Engine Tests
# ════════════════════════════════════════════════════════════════

class TestPolicy:
    def test_hold_when_fresh_and_valid(self):
        pos = _make_active_position(frac_in=0.70)
        reval = _make_reval(pos, current_frac_in=0.68)
        decision = evaluate_position(pos, reval)
        assert decision.action == PositionAction.HOLD.value
        assert decision.new_state == PositionState.OPEN_VALIDATED.value

    def test_exit_when_frac_in_below_minimum(self):
        pos = _make_active_position(frac_in=0.65)
        reval = _make_reval(pos, current_frac_in=0.20)
        decision = evaluate_position(pos, reval)
        assert decision.action == PositionAction.EXIT.value
        assert "frac_in_below_minimum" in decision.primary_trigger

    def test_exit_on_severe_deterioration(self):
        pos = _make_active_position(frac_in=0.75)
        reval = _make_reval(pos, current_frac_in=0.45)  # -0.30 drop
        decision = evaluate_position(pos, reval)
        assert decision.action == PositionAction.EXIT.value

    def test_reduce_on_moderate_deterioration(self):
        pos = _make_active_position(frac_in=0.70)
        reval = _make_reval(pos, current_frac_in=0.52)  # -0.18 drop
        decision = evaluate_position(pos, reval)
        assert decision.action == PositionAction.REDUCE.value

    def test_exit_on_untrustworthy_data(self):
        pos = _make_active_position(frac_in=0.65)
        reval = _make_reval(pos, overall_staleness="UNTRUSTWORTHY")
        decision = evaluate_position(pos, reval)
        assert decision.action == PositionAction.EXIT.value

    def test_reduce_on_stale_same_day(self):
        pos = _make_active_position(frac_in=0.65, category="same_day")
        reval = _make_reval(pos, overall_staleness="STALE")
        decision = evaluate_position(pos, reval)
        assert decision.action == PositionAction.REDUCE.value

    def test_hold_on_stale_next_day(self):
        pos = _make_active_position(frac_in=0.65, category="next_day")
        reval = _make_reval(pos, overall_staleness="STALE")
        decision = evaluate_position(pos, reval)
        # Next-day stale → hold but flagged
        assert decision.action == PositionAction.HOLD.value
        assert decision.new_state == PositionState.OPEN_STALE.value

    def test_exit_on_observation_contradiction(self):
        pos = _make_active_position(frac_in=0.65, category="same_day")
        reval = _make_reval(
            pos,
            observation_danger=0.9,
            observation_contradiction=True,
        )
        decision = evaluate_position(pos, reval)
        assert decision.action == PositionAction.EXIT.value

    def test_reduce_on_moderate_danger(self):
        pos = _make_active_position(frac_in=0.65, category="same_day")
        reval = _make_reval(pos, observation_danger=0.65)
        decision = evaluate_position(pos, reval)
        assert decision.action == PositionAction.REDUCE.value

    def test_pm_am_invalidated_weak(self):
        pos = _make_active_position(frac_in=0.65)
        reval = _make_reval(pos, current_frac_in=0.20)
        decision = evaluate_position(
            pos, reval,
            is_pm_am_reconciliation=True,
            am_still_qualifies=False,
        )
        assert decision.action == PositionAction.EXIT.value
        assert "am_invalidated" in decision.primary_trigger

    def test_pm_am_invalidated_residual(self):
        pos = _make_active_position(frac_in=0.65)
        reval = _make_reval(pos, current_frac_in=0.45)
        decision = evaluate_position(
            pos, reval,
            is_pm_am_reconciliation=True,
            am_still_qualifies=False,
        )
        assert decision.action == PositionAction.REDUCE.value

    def test_reduce_details_populated(self):
        pos = _make_active_position(frac_in=0.70, n_contracts=10)
        reval = _make_reval(pos, current_frac_in=0.52)
        decision = evaluate_position(pos, reval)
        assert decision.action == PositionAction.REDUCE.value
        assert decision.reduce_qty is not None
        assert decision.reduce_qty > 0
        assert decision.reduce_target_count is not None
        assert decision.reduce_target_count < 10

    def test_min_hold_period_respected(self):
        """Positions entered very recently should not be managed."""
        pos = _make_active_position(frac_in=0.70, entry_age_minutes=5)
        # Entry was 5 min ago (within min_hold=30)
        reval = _make_reval(pos, current_frac_in=0.20)  # would normally exit
        config = PolicyConfig(min_hold_minutes=30.0)
        decision = evaluate_position(pos, reval, config=config)
        assert decision.action == PositionAction.HOLD.value
        assert "min_hold_period" in decision.primary_trigger


# ════════════════════════════════════════════════════════════════
# Phase 2: PM→AM Reconciliation Tests
# ════════════════════════════════════════════════════════════════

class TestPMAmReconciliation:
    def test_still_valid(self):
        result = classify_pm_position(0.65, 0.62, True, 3, top_k=10)
        assert result == "STILL_VALID"

    def test_invalidated(self):
        result = classify_pm_position(0.65, 0.40, False, None)
        assert result == "INVALIDATED"

    def test_weakened(self):
        result = classify_pm_position(0.75, 0.55, True, 5)
        assert result == "WEAKENED"

    def test_outranked(self):
        result = classify_pm_position(0.65, 0.60, True, 15, top_k=10)
        assert result == "OUTRANKED"

    def test_no_data(self):
        result = classify_pm_position(0.65, None, True, None)
        assert result == "NO_DATA"


# ════════════════════════════════════════════════════════════════
# Phase 7: Market Stops Tests
# ════════════════════════════════════════════════════════════════

class TestMarketStops:
    def test_no_trigger_normal_conditions(self):
        pos = _make_active_position(no_price_cents=72)
        reval = _make_reval(pos, current_no_bid=70, current_no_ask=73)
        result = evaluate_market_stops(pos, reval)
        assert not result.triggered

    def test_spread_blowout(self):
        pos = _make_active_position(no_price_cents=72)
        reval = _make_reval(pos, current_no_bid=60, current_no_ask=85)
        reval.current_spread_cents = 25
        result = evaluate_market_stops(pos, reval)
        assert result.triggered
        assert "spread_blowout" in result.reason

    def test_adverse_mtm_without_model_support(self):
        pos = _make_active_position(no_price_cents=72)
        reval = _make_reval(
            pos,
            current_no_bid=55,  # 17c adverse move
            current_no_ask=58,
            current_frac_in=0.30,  # weak model
        )
        reval.current_spread_cents = 3
        config = MarketStopConfig(max_adverse_cents=15)
        result = evaluate_market_stops(pos, reval, config)
        assert result.triggered
        assert "adverse_mtm" in result.reason

    def test_adverse_mtm_with_strong_model_holds(self):
        pos = _make_active_position(no_price_cents=72, frac_in=0.70)
        reval = _make_reval(
            pos,
            current_no_bid=55,  # 17c adverse move
            current_no_ask=58,
            current_frac_in=0.65,  # strong model
        )
        reval.current_spread_cents = 3
        # edge_deterioration_abs = 0.65 - 0.70 = -0.05 (mild)
        reval.edge_deterioration_abs = -0.05
        config = MarketStopConfig(max_adverse_cents=15)
        result = evaluate_market_stops(pos, reval, config)
        assert not result.triggered  # model strong → hold despite MTM

    def test_no_quote_exits(self):
        pos = _make_active_position()
        reval = RevaluationSnapshot(
            position_id=pos.entry.position_id,
            ticker=pos.entry.ticker,
            has_fresh_quote=False,
        )
        result = evaluate_market_stops(pos, reval)
        assert result.triggered
        assert "no_quote" in result.reason


# ════════════════════════════════════════════════════════════════
# Phase 3: Revaluation Tests
# ════════════════════════════════════════════════════════════════

class TestRevaluation:
    def test_revalue_with_fresh_ensemble(self):
        pos = _make_active_position(frac_in=0.65)
        # Create ensemble with most members inside bracket [54.5, 56.5)
        members = np.random.normal(55.5, 0.8, 51)
        reval = revalue_position(
            position=pos,
            current_members=members,
            current_quote={"yes_bid": 28, "yes_ask": 30},
            observation=None,
            forecast_age_hours=10.0,
            forecast_vintage="12z",
        )
        assert reval.has_fresh_forecast
        assert reval.current_frac_in is not None
        assert reval.current_frac_in > 0

    def test_revalue_without_ensemble(self):
        pos = _make_active_position(frac_in=0.65)
        reval = revalue_position(
            position=pos,
            current_members=None,
            current_quote={"yes_bid": 28, "yes_ask": 30},
            observation=None,
            forecast_age_hours=None,
        )
        assert not reval.has_fresh_forecast
        assert reval.current_frac_in is None

    def test_revalue_with_observation(self):
        pos = _make_active_position(frac_in=0.65, category="same_day")
        obs = ObservationState(
            city="Chicago",
            current_temp_f=55.0,
            running_max_f=55.2,
            observation_ts_utc=datetime.now(ZoneInfo("UTC")).isoformat(),
            hours_remaining=4.0,
        )
        reval = revalue_position(
            position=pos,
            current_members=None,
            current_quote=None,
            observation=obs,
            forecast_age_hours=10.0,
        )
        assert reval.has_fresh_observation
        assert reval.observation_danger_score is not None

    def test_staleness_classified(self):
        pos = _make_active_position(frac_in=0.65, category="same_day")
        reval = revalue_position(
            position=pos,
            current_members=None,
            current_quote=None,
            observation=None,
            forecast_age_hours=20.0,  # very stale for same-day
        )
        assert reval.forecast_staleness == StalenessClass.UNTRUSTWORTHY.value

    def test_quote_prices_derived_correctly(self):
        pos = _make_active_position()
        reval = revalue_position(
            position=pos,
            current_members=None,
            current_quote={"yes_bid": 25, "yes_ask": 28},
            observation=None,
            forecast_age_hours=10.0,
        )
        assert reval.current_no_ask == 75  # 100 - yes_bid
        assert reval.current_no_bid == 72  # 100 - yes_ask
        assert reval.current_spread_cents == 3


# ════════════════════════════════════════════════════════════════
# Integration Tests
# ════════════════════════════════════════════════════════════════

class TestIntegration:
    def test_pm_position_weakens_am_auto_exit(self):
        """A PM position that deteriorates badly in AM gets auto-exited."""
        pos = _make_active_position(frac_in=0.70)
        # AM shows massive deterioration
        reval = _make_reval(pos, current_frac_in=0.20)
        decision = evaluate_position(
            pos, reval,
            is_pm_am_reconciliation=True,
            am_still_qualifies=False,
        )
        assert decision.action == PositionAction.EXIT.value

    def test_same_day_dangerous_observation_reduces(self):
        """Same-day position with dangerous observations gets reduced."""
        pos = _make_active_position(frac_in=0.65, category="same_day")
        reval = _make_reval(pos, observation_danger=0.65)
        decision = evaluate_position(pos, reval)
        assert decision.action == PositionAction.REDUCE.value

    def test_stale_same_day_gets_reduced(self):
        """Same-day position with stale data gets reduced."""
        pos = _make_active_position(frac_in=0.65, category="same_day")
        reval = _make_reval(pos, overall_staleness="STALE")
        decision = evaluate_position(pos, reval)
        assert decision.action == PositionAction.REDUCE.value

    def test_valid_position_held(self):
        """Position that's still strong gets held."""
        pos = _make_active_position(frac_in=0.70)
        reval = _make_reval(pos, current_frac_in=0.68)
        decision = evaluate_position(pos, reval)
        assert decision.action == PositionAction.HOLD.value
        assert decision.new_state == PositionState.OPEN_VALIDATED.value

    def test_market_stop_overrides_policy_hold(self):
        """Market stop triggers even when policy says hold."""
        pos = _make_active_position(frac_in=0.65, no_price_cents=72)
        reval = _make_reval(
            pos,
            current_frac_in=0.60,
            current_no_bid=None,
            current_no_ask=None,
        )
        reval.has_fresh_quote = False
        stop = evaluate_market_stops(pos, reval)
        assert stop.triggered


# ════════════════════════════════════════════════════════════════
# Position Store Tests (using tmp_path)
# ════════════════════════════════════════════════════════════════

class TestPositionStore:
    def test_record_and_retrieve(self, tmp_path):
        store = PositionStore(tmp_path / "positions")
        entry = _make_entry()
        store.record_entry(entry)

        assert store.n_active == 1
        assert entry.ticker in store.get_held_tickers()
        pos = store.get_position_by_ticker(entry.ticker)
        assert pos is not None
        assert pos.entry.position_id == entry.position_id

    def test_close_removes_from_active(self, tmp_path):
        store = PositionStore(tmp_path / "positions")
        entry = _make_entry()
        store.record_entry(entry)
        store.close_position(entry.position_id, "test_close")
        assert store.n_active == 0
        assert entry.ticker not in store.get_held_tickers()

    def test_persistence_across_reload(self, tmp_path):
        data_dir = tmp_path / "positions"
        store1 = PositionStore(data_dir)
        entry = _make_entry()
        store1.record_entry(entry)

        # Reload
        store2 = PositionStore(data_dir)
        assert store2.n_active == 1
        pos = store2.get_position_by_ticker(entry.ticker)
        assert pos is not None

    def test_same_day_filter(self, tmp_path):
        store = PositionStore(tmp_path / "positions")
        today = date.today()
        e1 = _make_entry(ticker="T1", event_date=today.isoformat())
        e2 = _make_entry(
            ticker="T2",
            event_date=(today + timedelta(days=1)).isoformat(),
        )
        store.record_entry(e1)
        store.record_entry(e2)

        same_day = store.get_same_day_positions(today)
        assert len(same_day) == 1
        assert same_day[0].entry.ticker == "T1"

    def test_purge_settled(self, tmp_path):
        store = PositionStore(tmp_path / "positions")
        yesterday = date.today() - timedelta(days=1)
        entry = _make_entry(event_date=yesterday.isoformat())
        store.record_entry(entry)
        n = store.purge_settled(yesterday)
        assert n == 1
        assert store.n_active == 0
