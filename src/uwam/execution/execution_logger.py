"""Execution logger — every action logged to append-only JSONL files.

Three log streams in data/execution/:
  intents.jsonl  — every OrderIntent created
  orders.jsonl   — every state transition, check, verification
  cycle.jsonl    — per-cycle summary
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)


class ExecutionLogger:
    """Structured execution logger with JSONL persistence."""

    def __init__(self, log_dir: Path):
        self._log_dir = log_dir
        self._log_dir.mkdir(parents=True, exist_ok=True)

    def log_intent(self, intent) -> None:
        self._append("intents.jsonl", {
            "event": "intent_created",
            "ts": intent.created_ts_utc.isoformat(),
            "cycle_id": intent.cycle_id,
            "intent_id": intent.intent_id,
            "ticker": intent.ticker,
            "city": intent.city,
            "event_date": intent.event_date,
            "side": intent.side,
            "target_count": intent.target_count,
            "limit_price_cents": intent.limit_price_cents,
            "max_cost_cents": intent.max_cost_cents,
            "estimated_fee_dollars": intent.estimated_fee_dollars,
            "score": intent.score.score,
            "frac_in": intent.score.frac_in,
            "ens_mean": intent.score.ens_mean,
            "ens_std": intent.score.ens_std,
            "n_members": intent.score.n_members,
            "yes_bid": intent.quote.yes_bid,
            "yes_ask": intent.quote.yes_ask,
            "price_source": intent.quote.price_source,
            "strategy": intent.strategy_name,
            "version": intent.strategy_version,
            "mode": intent.deployment_mode,
        })

    def log_checks(self, summary) -> None:
        self._append("orders.jsonl", {
            "event": "pre_order_checks",
            "ts": summary.checked_ts_utc.isoformat(),
            "intent_id": summary.intent_id,
            "ticker": summary.ticker,
            "all_passed": summary.all_passed,
            "blocking_reason": summary.blocking_reason,
            "checks": [
                {"name": c.check_name, "passed": c.passed,
                 "reason": c.reason, "value": c.value, "threshold": c.threshold}
                for c in summary.checks
            ],
        })

    def log_submission(self, intent, record, api_response: dict) -> None:
        self._append("orders.jsonl", {
            "event": "submission",
            "ts": datetime.now(ZoneInfo("UTC")).isoformat(),
            "cycle_id": record.cycle_id,
            "intent_id": record.intent_id,
            "order_record_id": record.order_record_id,
            "client_order_id": record.client_order_id,
            "exchange_order_id": record.exchange_order_id,
            "ticker": record.ticker,
            "side": record.side,
            "count": record.submitted_count,
            "limit_price_cents": record.limit_price_cents,
            "status": record.status.value,
            "api_response": api_response,
        })

    def log_state_transition(self, record, old_status: str, new_status: str,
                             reason: str) -> None:
        self._append("orders.jsonl", {
            "event": "state_transition",
            "ts": datetime.now(ZoneInfo("UTC")).isoformat(),
            "intent_id": record.intent_id,
            "order_record_id": record.order_record_id,
            "ticker": record.ticker,
            "from": old_status,
            "to": new_status,
            "reason": reason,
        })

    def log_cycle_summary(self, cycle) -> None:
        self._append("cycle.jsonl", {
            "event": "cycle_complete",
            "ts": cycle.finished_ts_utc.isoformat(),
            "cycle_id": cycle.cycle_id,
            "mode": cycle.mode,
            "n_intents": len(cycle.results),
            "n_filled": cycle.n_filled,
            "n_rejected": cycle.n_rejected,
            "n_cancelled": cycle.n_cancelled,
            "n_failed": cycle.n_failed,
            "n_dry_run": cycle.n_dry_run,
            "total_cost_cents": cycle.total_cost_cents,
            "total_fees_dollars": cycle.total_fees_dollars,
            "balance_before_cents": cycle.balance_before_cents,
            "balance_after_cents": cycle.balance_after_cents,
            "duration_seconds": (cycle.finished_ts_utc - cycle.started_ts_utc).total_seconds(),
        })

    def _append(self, filename: str, record: dict) -> None:
        path = self._log_dir / filename
        try:
            with open(path, "a") as f:
                f.write(json.dumps(record, default=str) + "\n")
        except Exception as e:
            logger.error("Failed to write log %s: %s", path, e)
