"""Active Position Manager — the top-level orchestrator.

Integrates all active management layers into a single interface
that the daemon can call. Supports shadow and live modes.

Responsibilities:
  1. Record entry snapshots when new positions are opened
  2. Run PM→AM reconciliation during AM window
  3. Run intraday revaluation at scheduled checkpoints
  4. Apply policy engine + market stops
  5. Output exit/reduce orders (shadow: log only, live: execute)
  6. Log all decisions and events

Does NOT touch the entry engine — layers on top only.
"""
from __future__ import annotations

import logging
import uuid
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from uwam.positions.models import (
    EntrySnapshot,
    PositionAction,
    PositionState,
    PositionCategory,
    WindowSource,
    PositionLifecycleEvent,
)
from uwam.positions.store import PositionStore, ActivePosition
from uwam.active.revalue import revalue_position
from uwam.active.policy import evaluate_position, PolicyConfig, DEFAULT_POLICY_CONFIG
from uwam.active.market_stops import (
    evaluate_market_stops,
    MarketStopConfig,
    DEFAULT_MARKET_STOP_CONFIG,
)
from uwam.active.reconcile_pm_am import reconcile_pm_positions, ReconciliationResult
from uwam.active.observation_override import ObservationState
from uwam.active.staleness import StalenessConfig, DEFAULT_STALENESS_CONFIG

logger = logging.getLogger(__name__)


class ActiveMode:
    """Active management runtime modes."""
    DISABLED = "disabled"           # No active management
    SHADOW = "shadow_active"        # Log decisions, no execution
    LIVE = "live_active"            # Execute exits/reductions


class ActiveManager:
    """Top-level active position management orchestrator.

    Usage in daemon:
        manager = ActiveManager(root / "data" / "positions", mode="shadow_active")

        # After entry cycle fills:
        for intent, result in filled_orders:
            manager.record_entry_from_intent(intent, result, window_name)

        # During AM window:
        manager.run_pm_am_reconciliation(city_members, quotes)

        # During intraday checkpoints:
        manager.run_intraday_revaluation(city_members, quotes, observations)

        # Daily cleanup:
        manager.purge_settled(yesterday)
    """

    def __init__(
        self,
        data_dir: Path,
        mode: str = ActiveMode.SHADOW,
        policy_config: PolicyConfig = DEFAULT_POLICY_CONFIG,
        market_stop_config: MarketStopConfig = DEFAULT_MARKET_STOP_CONFIG,
        staleness_config: StalenessConfig = DEFAULT_STALENESS_CONFIG,
    ):
        self.mode = mode
        self.policy_config = policy_config
        self.market_stop_config = market_stop_config
        self.staleness_config = staleness_config
        self.store = PositionStore(data_dir)

        logger.info("ActiveManager initialized: mode=%s, %d active positions",
                     mode, self.store.n_active)

    # ── Entry recording ──

    def record_entry_from_intent(
        self,
        intent,
        fill_result,
        window_name: str,
        target_date: date | None = None,
    ) -> EntrySnapshot | None:
        """Record a new position from a filled order intent.

        Args:
            intent: OrderIntent that was filled.
            fill_result: Result from executor (with fill details).
            window_name: "primary_pm" or "secondary_am".
            target_date: Settlement date (derived from intent if not provided).

        Returns:
            EntrySnapshot if recorded, None if skipped.
        """
        if self.mode == ActiveMode.DISABLED:
            return None

        # Determine position category
        now_et = datetime.now(ZoneInfo("America/New_York"))
        today = now_et.date()
        event_date = target_date or date.fromisoformat(intent.event_date)

        if event_date == today:
            category = PositionCategory.SAME_DAY.value
        else:
            category = PositionCategory.NEXT_DAY.value

        # Determine forecast vintage from window
        vintage = "12z" if window_name == "primary_pm" else "00z"

        entry = EntrySnapshot(
            position_id=EntrySnapshot.create_id(),
            ticker=intent.ticker,
            city=intent.city,
            event_date=intent.event_date,
            side=intent.side,
            market_type="B",
            threshold_low=0.0,  # not in OrderIntent currently
            threshold_high=0.0,
            entry_ts_utc=datetime.now(ZoneInfo("UTC")).isoformat(),
            entry_cycle_id=intent.cycle_id,
            window_source=window_name,
            position_category=category,
            entry_yes_bid=intent.quote.yes_bid,
            entry_yes_ask=intent.quote.yes_ask,
            entry_no_bid=intent.quote.no_bid,
            entry_no_ask=intent.quote.no_ask,
            entry_spread_cents=intent.quote.spread_cents,
            entry_price_source=intent.quote.price_source,
            entry_count=intent.target_count,
            entry_limit_price_cents=intent.limit_price_cents,
            entry_cost_dollars=intent.max_cost_cents / 100.0,
            entry_fee_dollars=intent.estimated_fee_dollars,
            entry_score=intent.score.score,
            entry_score_name=intent.score.score_name,
            entry_frac_in=intent.score.frac_in,
            entry_frac_above=intent.score.frac_above,
            entry_frac_below=intent.score.frac_below,
            entry_ens_mean=intent.score.ens_mean,
            entry_ens_std=intent.score.ens_std,
            entry_n_members=intent.score.n_members,
            entry_no_price=intent.limit_price_cents / 100.0,
            entry_yes_price=1.0 - intent.limit_price_cents / 100.0,
            strategy_name=intent.strategy_name,
            strategy_version=intent.strategy_version,
            deployment_mode=intent.deployment_mode,
            forecast_vintage=vintage,
        )
        self.store.record_entry(entry)
        return entry

    # ── PM→AM Reconciliation ──

    def run_pm_am_reconciliation(
        self,
        city_members: dict[str, np.ndarray],
        current_quotes: dict[str, dict],
        scored_universe: list[dict] | None = None,
    ) -> ReconciliationResult:
        """Run PM→AM reconciliation for all PM-held positions.

        Should be called during the AM window.

        Args:
            city_members: Fresh 00z ensemble members per city.
            current_quotes: Current quotes per ticker.
            scored_universe: AM-scored universe for rank comparison.

        Returns:
            ReconciliationResult with decisions.
        """
        if self.mode == ActiveMode.DISABLED:
            return ReconciliationResult()

        cycle_id = f"reconcile-{str(uuid.uuid4())[:8]}"
        logger.info("[active] Running PM→AM reconciliation (cycle=%s)", cycle_id)

        result = reconcile_pm_positions(
            store=self.store,
            city_members=city_members,
            current_quotes=current_quotes,
            reval_cycle_id=cycle_id,
            policy_config=self.policy_config,
            scored_universe=scored_universe,
        )

        # Record decisions and events
        for reval in result.revaluations:
            self.store.record_revaluation(reval)

        for decision in result.decisions:
            self.store.record_decision(decision)

            # Execute action (shadow: log only)
            if decision.action in (PositionAction.EXIT.value, PositionAction.REDUCE.value):
                self._execute_management_action(decision)

        logger.info("[active] Reconciliation complete: %s", result.summary())
        return result

    # ── Intraday Revaluation ──

    def run_intraday_revaluation(
        self,
        city_members: dict[str, np.ndarray] | None = None,
        current_quotes: dict[str, dict] | None = None,
        observations: dict[str, ObservationState] | None = None,
        scored_universe: list[dict] | None = None,
    ) -> list:
        """Run intraday revaluation for same-day positions.

        Args:
            city_members: Fresh ensemble members per city (may be None if stale).
            current_quotes: Current quotes per ticker.
            observations: Current weather observations per city.
            scored_universe: Current scored universe for rank comparison.

        Returns:
            List of PositionDecision objects.
        """
        if self.mode == ActiveMode.DISABLED:
            return []

        today = datetime.now(ZoneInfo("America/New_York")).date()
        same_day = self.store.get_same_day_positions(today)
        if not same_day:
            logger.info("[active] No same-day positions to revalue")
            return []

        cycle_id = f"intraday-{str(uuid.uuid4())[:8]}"
        logger.info("[active] Intraday revaluation: %d same-day positions", len(same_day))
        decisions = []

        for position in same_day:
            if position.state == PositionState.CLOSED:
                continue

            entry = position.entry
            city = entry.city
            ticker = entry.ticker

            # Gather inputs
            members = city_members.get(city) if city_members else None
            quote = current_quotes.get(ticker) if current_quotes else None
            obs = observations.get(city) if observations else None

            # Compute forecast age (approximate)
            forecast_age = None
            if entry.forecast_vintage:
                # 00z vintage: hours since midnight UTC
                now_utc = datetime.now(ZoneInfo("UTC"))
                if entry.forecast_vintage == "00z":
                    forecast_age = now_utc.hour + now_utc.minute / 60.0
                elif entry.forecast_vintage == "12z":
                    forecast_age = (now_utc.hour - 12) + now_utc.minute / 60.0
                    if forecast_age < 0:
                        forecast_age += 24

            # Revalue
            reval = revalue_position(
                position=position,
                current_members=members,
                current_quote=quote,
                observation=obs,
                forecast_age_hours=forecast_age,
                forecast_vintage=entry.forecast_vintage,
                reval_cycle_id=cycle_id,
                staleness_config=self.staleness_config,
                scored_universe=scored_universe,
            )
            self.store.record_revaluation(reval)

            # Policy
            decision = evaluate_position(
                position=position,
                reval=reval,
                config=self.policy_config,
                decision_cycle_id=cycle_id,
            )

            # Market stops (secondary)
            if decision.action == PositionAction.HOLD.value:
                stop = evaluate_market_stops(
                    position, reval, self.market_stop_config,
                )
                if stop.triggered:
                    decision.action = PositionAction.EXIT.value
                    decision.new_state = PositionState.EXIT_SIGNALLED.value
                    decision.reasons.append(f"market_stop: {stop.reason}")
                    decision.primary_trigger = f"market_stop: {stop.reason}"

            self.store.record_decision(decision)
            decisions.append(decision)

            if decision.action in (PositionAction.EXIT.value, PositionAction.REDUCE.value):
                self._execute_management_action(decision)

        return decisions

    # ── Execution ──

    def _execute_management_action(self, decision) -> None:
        """Execute a management action (exit or reduce).

        In SHADOW mode: log only.
        In LIVE mode: submit exit orders to Kalshi.
        """
        if self.mode == ActiveMode.SHADOW:
            logger.info("[SHADOW] Would %s %s (reason: %s)",
                         decision.action, decision.ticker, decision.primary_trigger)
            return

        if self.mode == ActiveMode.LIVE:
            # TODO: Implement live exit order submission
            # This requires:
            #   1. Get current orderbook for the ticker
            #   2. Place sell NO at bid (or buy YES at ask)
            #   3. Verify fill
            #   4. Update position store
            logger.warning("[LIVE] Exit execution NOT YET IMPLEMENTED for %s",
                          decision.ticker)

    # ── Lifecycle ──

    def purge_settled(self, settled_date: date) -> int:
        """Remove settled positions from active store."""
        return self.store.purge_settled(settled_date)

    def get_held_tickers(self) -> set[str]:
        """Return currently held tickers (for entry engine dedup)."""
        return self.store.get_held_tickers()

    @property
    def n_active(self) -> int:
        return self.store.n_active

    def status_summary(self) -> dict:
        """Return summary of active management state."""
        positions = self.store.get_active_positions()
        by_state = {}
        for p in positions:
            s = p.state.value
            by_state[s] = by_state.get(s, 0) + 1

        today = datetime.now(ZoneInfo("America/New_York")).date()
        same_day = len(self.store.get_same_day_positions(today))
        next_day = len(self.store.get_next_day_positions(today))

        return {
            "mode": self.mode,
            "n_active": self.n_active,
            "same_day": same_day,
            "next_day": next_day,
            "by_state": by_state,
        }
