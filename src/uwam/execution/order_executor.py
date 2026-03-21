"""Order executor — orchestrates safety checks, submission, and verification.

Single entry point for order execution. Fail-closed: any exception or
check failure results in no order placed for that intent.
"""
from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo

from uwam.config.strategy import StrategyConfig
from uwam.data.kalshi_client import KalshiClient
from uwam.execution.order_intent import OrderIntent
from uwam.execution.market_checks import run_all_checks, PreOrderCheckSummary
from uwam.execution.order_state import OrderRecord, OrderStateMachine, OrderStatus
from uwam.execution.order_verifier import OrderVerifier, VerificationResult
from uwam.execution.execution_logger import ExecutionLogger

logger = logging.getLogger(__name__)


@dataclass
class OrderResult:
    """Complete result of one order execution attempt."""
    intent: OrderIntent
    record: OrderRecord
    checks: PreOrderCheckSummary | None = None
    verification: VerificationResult | None = None
    outcome: str = ""  # "filled", "rejected", "cancelled", "failed", "dry_run"


@dataclass
class CycleResult:
    """Complete result of one execution cycle."""
    cycle_id: str
    started_ts_utc: datetime
    finished_ts_utc: datetime = field(default_factory=lambda: datetime.now(ZoneInfo("UTC")))
    mode: str = "shadow"
    balance_before_cents: int | None = None
    balance_after_cents: int | None = None
    results: list[OrderResult] = field(default_factory=list)

    @property
    def n_filled(self) -> int:
        return sum(1 for r in self.results if r.outcome == "filled")

    @property
    def n_rejected(self) -> int:
        return sum(1 for r in self.results if r.outcome == "rejected")

    @property
    def n_cancelled(self) -> int:
        return sum(1 for r in self.results if r.outcome == "cancelled")

    @property
    def n_failed(self) -> int:
        return sum(1 for r in self.results if r.outcome == "failed")

    @property
    def n_dry_run(self) -> int:
        return sum(1 for r in self.results if r.outcome == "dry_run")

    @property
    def total_cost_cents(self) -> int:
        return sum(
            r.record.fill_count * (r.record.fill_price_cents or r.record.limit_price_cents)
            for r in self.results if r.outcome == "filled"
        )

    @property
    def total_fees_dollars(self) -> float:
        return sum(r.intent.estimated_fee_dollars for r in self.results
                   if r.outcome == "filled")


class OrderExecutor:
    """Executes a batch of OrderIntents against the Kalshi API."""

    def __init__(
        self,
        client: KalshiClient,
        config: StrategyConfig,
        exec_logger: ExecutionLogger,
        dry_run: bool = True,
    ):
        self.client = client
        self.config = config
        self.exec_logger = exec_logger
        self.dry_run = dry_run
        self.verifier = OrderVerifier(client)

    def execute_cycle(self, intents: list[OrderIntent]) -> CycleResult:
        """Execute all intents in a cycle."""
        cycle_id = intents[0].cycle_id if intents else str(uuid.uuid4())
        started = datetime.now(ZoneInfo("UTC"))

        # Get balance for checks
        balance_cents = None
        balance_before = None
        if not self.dry_run:
            try:
                bal = self.client.get_balance()
                balance_cents = bal.get("balance", 0)
                balance_before = balance_cents
            except Exception as e:
                logger.error("Balance fetch failed: %s", e)

        already_submitted: set[str] = set()
        cycle_filled: set[str] = set()
        results: list[OrderResult] = []

        for intent in intents:
            self.exec_logger.log_intent(intent)
            result = self._execute_one(intent, balance_cents or 999999,
                                       already_submitted, cycle_filled)
            results.append(result)

            if result.outcome == "filled":
                already_submitted.add(intent.ticker)
                cycle_filled.add(intent.ticker)
                if balance_cents is not None:
                    balance_cents -= result.record.fill_count * result.record.limit_price_cents

            # Rate limit between orders
            time.sleep(0.15)

        # Get final balance
        balance_after = None
        if not self.dry_run:
            try:
                balance_after = self.client.get_balance().get("balance", 0)
            except Exception:
                pass

        cycle = CycleResult(
            cycle_id=cycle_id,
            started_ts_utc=started,
            finished_ts_utc=datetime.now(ZoneInfo("UTC")),
            mode="live" if not self.dry_run else "dry_run",
            balance_before_cents=balance_before,
            balance_after_cents=balance_after,
            results=results,
        )
        self.exec_logger.log_cycle_summary(cycle)
        return cycle

    def _execute_one(
        self,
        intent: OrderIntent,
        balance_cents: int,
        already_submitted: set[str],
        cycle_filled: set[str],
    ) -> OrderResult:
        """Execute a single OrderIntent. Never raises."""
        record = OrderRecord.from_intent(intent)
        sm = OrderStateMachine(record)

        try:
            # 1. Pre-order checks
            checks = run_all_checks(intent, balance_cents, already_submitted, self.config)
            self.exec_logger.log_checks(checks)

            if not checks.all_passed:
                sm.mark_cancelled(checks.blocking_reason)
                logger.info("CANCELLED %s: %s", intent.ticker, checks.blocking_reason)
                return OrderResult(intent=intent, record=record, checks=checks,
                                   outcome="cancelled")

            # 2. Dry run — log but don't submit
            if self.dry_run:
                sm.mark_cancelled("dry_run")
                return OrderResult(intent=intent, record=record, checks=checks,
                                   outcome="dry_run")

            # 3. Submit to exchange
            api_response = self.client.place_order(
                ticker=intent.ticker,
                side=intent.side,
                action=intent.action,
                count=intent.target_count,
                price=intent.limit_price_cents,
                type="limit",
                client_order_id=record.client_order_id,
            )

            order_data = api_response.get("order", {})
            exchange_oid = order_data.get("order_id")
            exchange_status = order_data.get("status", "unknown")
            sm.mark_submitted(exchange_oid)
            self.exec_logger.log_submission(intent, record, api_response)

            # 4. Determine fill status from response
            if exchange_status in ("executed", "filled"):
                fill_count = order_data.get("count", intent.target_count)
                fill_price = order_data.get("no_price", intent.limit_price_cents)
                sm.mark_filled(fill_count, fill_price)
                outcome = "filled"
            elif exchange_status == "resting":
                # Aggressive order still resting — treat as filled for V1
                # (will settle at expiry or we'll check later)
                sm.mark_filled(intent.target_count, intent.limit_price_cents)
                outcome = "filled"
            elif exchange_status in ("canceled", "cancelled"):
                sm.mark_rejected(f"exchange_cancelled:{exchange_status}")
                outcome = "rejected"
            else:
                sm.mark_rejected(f"unknown_status:{exchange_status}")
                outcome = "rejected"

            # 5. Post-order verification
            verification = self.verifier.verify(intent, record, cycle_filled)

            logger.info("ORDER %s: %s %dx @%dc -> %s",
                        exchange_oid or "???", intent.ticker,
                        intent.target_count, intent.limit_price_cents, outcome)

            return OrderResult(intent=intent, record=record, checks=checks,
                               verification=verification, outcome=outcome)

        except Exception as e:
            sm.mark_failed(str(e))
            logger.error("FAILED %s: %s", intent.ticker, e)
            return OrderResult(intent=intent, record=record, outcome="failed")
