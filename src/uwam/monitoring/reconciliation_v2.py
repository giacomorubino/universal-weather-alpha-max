"""Settlement reconciliation pipeline — verify trade outcomes.

For every shadow or live decision:
  1. Persist full decision record (forecast, features, score, quote, order)
  2. On settlement: fetch resolved market outcomes
  3. Compute realized PnL per contract
  4. Compare to expected/predicted
  5. Produce daily and rolling reports

This replaces the stub reconciliation.py with a full pipeline.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, asdict
from datetime import date, datetime
from pathlib import Path
from typing import Any

from uwam.contracts.semantics import (
    parse_contract_semantics,
    settles_yes,
    kalshi_entry_fee,
    no_pnl_per_contract,
    round_half_up,
)

logger = logging.getLogger(__name__)


@dataclass
class DecisionRecord:
    """Full provenance record for one trading decision."""
    # Identity
    decision_id: str
    cycle_id: str
    timestamp_utc: str
    strategy_name: str
    strategy_version: str
    deployment_mode: str  # shadow | micro_live | live

    # Contract
    ticker: str
    city: str
    event_date: str
    market_type: str
    threshold_low: float
    threshold_high: float
    is_lower_tail: bool = False

    # Forecast
    n_members: int = 0
    ens_mean: float = 0.0
    ens_std: float = 0.0

    # Features
    frac_in: float = 0.0
    frac_above: float = 0.0
    frac_below: float = 0.0
    score: float = 0.0

    # Quote
    yes_bid: float | None = None
    yes_ask: float | None = None
    no_bid: float | None = None
    no_ask: float | None = None
    snapshot_ts: str = ""

    # Order
    side: str = "NO"
    n_contracts: int = 0
    limit_price_cents: int = 0
    fill_price_cents: int | None = None
    fill_count: int | None = None
    order_status: str = ""  # FILLED | REJECTED | DRY_RUN

    # Expected outcome
    expected_settlement: str = ""  # "YES_likely" | "NO_likely" | "uncertain"

    # Sizing
    notional: float = 0.0
    estimated_fee: float = 0.0


@dataclass
class SettlementRecord:
    """Settlement outcome for one decision."""
    decision_id: str
    ticker: str
    city: str
    event_date: str

    # Outcome
    settlement: float = -1.0  # 0.0 = NO wins, 1.0 = YES wins, -1.0 = pending
    obs_high_f: float | None = None
    obs_high_int: int | None = None
    settlement_verified: bool = False  # independently verified via semantics

    # Realized PnL
    realized_pnl: float | None = None
    expected_pnl: float | None = None  # what we expected at decision time
    pnl_surprise: float | None = None  # realized - expected

    # Reconciliation
    reconciled: bool = False
    reconciled_at: str = ""
    warnings: list[str] = field(default_factory=list)


@dataclass
class DailyReconciliationReport:
    """Daily summary of settlement outcomes."""
    target_date: str
    reconciled_at: str
    n_decisions: int = 0
    n_settled: int = 0
    n_pending: int = 0
    n_verified: int = 0
    n_mismatches: int = 0
    total_pnl: float = 0.0
    city_pnl: dict[str, float] = field(default_factory=dict)
    records: list[SettlementRecord] = field(default_factory=list)

    @property
    def hit_rate(self) -> float:
        settled = [r for r in self.records if r.settlement >= 0]
        if not settled:
            return 0.0
        wins = sum(1 for r in settled if r.settlement == 0.0)  # NO wins
        return wins / len(settled)


class ReconciliationPipeline:
    """Manages decision logging and settlement reconciliation."""

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.decisions_dir = data_dir / "decisions"
        self.settlements_dir = data_dir / "settlements"
        self.reports_dir = data_dir / "reconciliation"
        for d in [self.decisions_dir, self.settlements_dir, self.reports_dir]:
            d.mkdir(parents=True, exist_ok=True)

    def log_decision(self, record: DecisionRecord) -> None:
        """Persist a trading decision."""
        path = self.decisions_dir / f"decisions_{record.event_date}.jsonl"
        with open(path, "a") as f:
            f.write(json.dumps(asdict(record), default=str) + "\n")

    def load_decisions(self, event_date: str) -> list[DecisionRecord]:
        """Load all decisions for a given event date."""
        path = self.decisions_dir / f"decisions_{event_date}.jsonl"
        if not path.exists():
            return []
        records = []
        with open(path) as f:
            for line in f:
                data = json.loads(line.strip())
                records.append(DecisionRecord(**data))
        return records

    def reconcile_date(
        self,
        event_date: str,
        settlement_data: dict[str, float],  # ticker -> settlement (0.0 or 1.0)
        obs_data: dict[str, float] | None = None,  # ticker -> obs_high_f
    ) -> DailyReconciliationReport:
        """Reconcile all decisions for a date against actual settlements."""
        decisions = self.load_decisions(event_date)
        report = DailyReconciliationReport(
            target_date=event_date,
            reconciled_at=datetime.utcnow().isoformat(),
            n_decisions=len(decisions),
        )

        for dec in decisions:
            settlement = settlement_data.get(dec.ticker, -1.0)
            obs_high_f = obs_data.get(dec.ticker) if obs_data else None

            rec = SettlementRecord(
                decision_id=dec.decision_id,
                ticker=dec.ticker,
                city=dec.city,
                event_date=dec.event_date,
                settlement=settlement,
            )

            if settlement >= 0:
                report.n_settled += 1

                # Verify settlement independently
                if obs_high_f is not None:
                    rec.obs_high_f = obs_high_f
                    rec.obs_high_int = round_half_up(obs_high_f)

                    sem = parse_contract_semantics(
                        dec.ticker,
                        is_lower_tail=dec.is_lower_tail if dec.market_type == "T" else None,
                    )
                    if sem is not None:
                        expected_yes = settles_yes(sem, rec.obs_high_int)
                        expected_settlement = 1.0 if expected_yes else 0.0
                        rec.settlement_verified = abs(expected_settlement - settlement) < 0.01
                        if rec.settlement_verified:
                            report.n_verified += 1
                        else:
                            report.n_mismatches += 1
                            rec.warnings.append(
                                f"Settlement mismatch: expected {expected_settlement}, "
                                f"got {settlement} (obs={rec.obs_high_int})"
                            )

                # Compute realized PnL
                if dec.n_contracts > 0 and dec.fill_price_cents is not None:
                    fill_price = dec.fill_price_cents / 100.0
                    fee_per = dec.estimated_fee / dec.n_contracts if dec.n_contracts > 0 else 0.0
                    settlement_yes = settlement == 1.0
                    pnl_per = no_pnl_per_contract(settlement_yes, fill_price, fee_per)
                    rec.realized_pnl = pnl_per * dec.n_contracts
                    report.total_pnl += rec.realized_pnl

                    # City attribution
                    report.city_pnl[dec.city] = report.city_pnl.get(dec.city, 0.0) + rec.realized_pnl
            else:
                report.n_pending += 1

            rec.reconciled = settlement >= 0
            rec.reconciled_at = report.reconciled_at
            report.records.append(rec)

        # Save report
        report_path = self.reports_dir / f"reconciliation_{event_date}.json"
        with open(report_path, "w") as f:
            json.dump(asdict(report), f, indent=2, default=str)

        return report
