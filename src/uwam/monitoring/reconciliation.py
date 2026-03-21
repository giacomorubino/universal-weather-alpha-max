"""Settlement reconciliation — compare shadow/live decisions to actual outcomes.

For each decision day:
  1. Load decision log (from shadow/live JSONL)
  2. Fetch settlement outcomes from Kalshi
  3. Compute realized PnL per contract
  4. Aggregate by city/date/bucket
  5. Detect drift vs replay expectations
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)


@dataclass
class SettledDecision:
    """One decision with its settlement outcome."""
    ticker: str
    city: str
    event_date: str
    market_type: str
    score: float
    yes_price: float
    no_price: float
    n_contracts: int
    notional: float
    fee: float
    settlement: float | None     # 0.0 = NO wins, 1.0 = YES wins, None = not yet settled
    realized_pnl: float | None   # actual PnL, None if not settled
    mode: str                     # "shadow" or "live"
    order_id: str | None = None


@dataclass
class ReconciliationReport:
    """Daily reconciliation report."""
    target_date: str
    reconciled_at: str
    n_decisions: int = 0
    n_settled: int = 0
    n_pending: int = 0
    total_pnl: float = 0.0
    decisions: list[SettledDecision] = field(default_factory=list)

    @property
    def hit_rate(self) -> float:
        wins = sum(1 for d in self.decisions if d.realized_pnl is not None and d.realized_pnl > 0)
        settled = sum(1 for d in self.decisions if d.realized_pnl is not None)
        return wins / settled if settled > 0 else 0.0

    def city_pnl(self) -> dict[str, float]:
        result = {}
        for d in self.decisions:
            if d.realized_pnl is not None:
                result[d.city] = result.get(d.city, 0.0) + d.realized_pnl
        return dict(sorted(result.items(), key=lambda x: x[1], reverse=True))

    def to_dict(self) -> dict:
        return {
            "target_date": self.target_date,
            "reconciled_at": self.reconciled_at,
            "n_decisions": self.n_decisions,
            "n_settled": self.n_settled,
            "n_pending": self.n_pending,
            "total_pnl": self.total_pnl,
            "hit_rate": self.hit_rate,
            "city_pnl": self.city_pnl(),
            "decisions": [
                {
                    "ticker": d.ticker, "city": d.city, "score": d.score,
                    "yes_price": d.yes_price, "settlement": d.settlement,
                    "realized_pnl": d.realized_pnl, "mode": d.mode,
                }
                for d in self.decisions
            ],
        }


def _kalshi_fee(n: int, yes_cents: int, rate: float = 0.07) -> float:
    p = yes_cents / 100.0
    raw = rate * n * p * (1 - p)
    return math.ceil(raw * 100) / 100


def load_shadow_decisions(log_dir: Path, target_date: str) -> list[dict]:
    """Load shadow/live decisions for a date from JSONL."""
    log_path = log_dir / f"shadow_{target_date}.jsonl"
    if not log_path.exists():
        return []
    decisions = []
    with open(log_path) as f:
        for line in f:
            record = json.loads(line.strip())
            decisions.append(record)
    return decisions


def reconcile_day(
    client,
    shadow_dir: Path,
    target_date: str,
    fee_rate: float = 0.07,
) -> ReconciliationReport:
    """Reconcile one day's decisions against settlement outcomes.

    Args:
        client: KalshiClient for fetching settlement data
        shadow_dir: directory containing shadow JSONL logs
        target_date: ISO date string (e.g. "2026-03-16")
        fee_rate: Kalshi fee rate
    """
    report = ReconciliationReport(
        target_date=target_date,
        reconciled_at=datetime.now(ZoneInfo("UTC")).isoformat(),
    )

    # Load decisions
    records = load_shadow_decisions(shadow_dir, target_date)
    if not records:
        return report

    # Get the most recent record's orders
    latest = records[-1]
    orders = latest.get("orders", [])
    selected = latest.get("selected", [])
    mode = latest.get("mode", "shadow")

    # Use orders if available, otherwise selected
    entries = orders if orders else selected

    for entry in entries:
        ticker = entry.get("ticker", "")
        city = entry.get("city", "")
        score = entry.get("score", 0.0)
        yes_price = entry.get("yes_price", 0.5)
        no_price = 1.0 - yes_price
        n_contracts = entry.get("n_contracts", 0)
        notional = entry.get("notional", n_contracts * no_price)
        fee = entry.get("fee", 0.0)

        # Fetch settlement outcome
        settlement = None
        realized_pnl = None
        try:
            market = client.get_market(ticker)
            result = market.get("result", "")
            if result == "no":
                settlement = 0.0
            elif result == "yes":
                settlement = 1.0
            # else still pending
        except Exception as e:
            logger.debug("Settlement fetch failed for %s: %s", ticker, e)

        if settlement is not None and n_contracts > 0:
            if settlement == 0.0:  # NO wins
                realized_pnl = n_contracts * yes_price - fee
            else:  # YES wins
                realized_pnl = -(n_contracts * no_price) - fee

        report.decisions.append(SettledDecision(
            ticker=ticker,
            city=city,
            event_date=target_date,
            market_type=entry.get("market_type", "B"),
            score=score,
            yes_price=yes_price,
            no_price=no_price,
            n_contracts=n_contracts,
            notional=notional,
            fee=fee,
            settlement=settlement,
            realized_pnl=realized_pnl,
            mode=mode,
            order_id=entry.get("order_id"),
        ))

    report.n_decisions = len(report.decisions)
    report.n_settled = sum(1 for d in report.decisions if d.settlement is not None)
    report.n_pending = report.n_decisions - report.n_settled
    report.total_pnl = sum(d.realized_pnl for d in report.decisions
                           if d.realized_pnl is not None)

    return report


def save_reconciliation(report: ReconciliationReport, output_dir: Path) -> Path:
    """Save reconciliation report as JSONL and markdown."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # JSONL
    jsonl_path = output_dir / f"reconciled_{report.target_date}.jsonl"
    with open(jsonl_path, "a") as f:
        f.write(json.dumps(report.to_dict(), default=str) + "\n")

    # Markdown summary
    md_path = output_dir / f"reconciled_{report.target_date}.md"
    lines = [
        f"# Settlement Reconciliation — {report.target_date}",
        f"",
        f"Reconciled: {report.reconciled_at}",
        f"",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Decisions | {report.n_decisions} |",
        f"| Settled | {report.n_settled} |",
        f"| Pending | {report.n_pending} |",
        f"| Total PnL | ${report.total_pnl:.2f} |",
        f"| Hit Rate | {report.hit_rate:.1%} |",
        f"",
        f"## Decisions",
        f"",
        f"| Ticker | City | Score | YES | Settlement | PnL |",
        f"|--------|------|-------|-----|------------|-----|",
    ]
    for d in report.decisions:
        settle_str = f"{d.settlement:.0f}" if d.settlement is not None else "pending"
        pnl_str = f"${d.realized_pnl:.2f}" if d.realized_pnl is not None else "-"
        lines.append(f"| {d.ticker} | {d.city} | {d.score:.3f} | "
                     f"${d.yes_price:.2f} | {settle_str} | {pnl_str} |")

    city_pnl = report.city_pnl()
    if city_pnl:
        lines.extend([
            f"",
            f"## City PnL",
            f"",
            f"| City | PnL |",
            f"|------|-----|",
        ])
        for city, pnl in city_pnl.items():
            lines.append(f"| {city} | ${pnl:.2f} |")

    with open(md_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    return md_path
