"""Pre-order safety checks — fail-closed on any data quality issue.

Every check returns a CheckResult. If any check fails, the order must
not be submitted. All checks are stateless pure functions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo

from uwam.config.strategy import StrategyConfig
from uwam.execution.order_intent import OrderIntent, QuoteSnapshot


@dataclass(frozen=True)
class CheckResult:
    """Result of one safety check."""
    check_name: str
    passed: bool
    reason: str = ""
    value: float | None = None
    threshold: float | None = None


@dataclass
class PreOrderCheckSummary:
    """Aggregated result of all pre-order checks."""
    intent_id: str
    ticker: str
    checks: list[CheckResult] = field(default_factory=list)
    checked_ts_utc: datetime = field(default_factory=lambda: datetime.now(ZoneInfo("UTC")))

    @property
    def all_passed(self) -> bool:
        return all(c.passed for c in self.checks)

    @property
    def blocking_reason(self) -> str:
        for c in self.checks:
            if not c.passed:
                return c.reason
        return ""


def check_quote_freshness(quote: QuoteSnapshot, max_age_seconds: float) -> CheckResult:
    age = quote.quote_age_seconds
    passed = age <= max_age_seconds
    return CheckResult("quote_freshness", passed,
                       "" if passed else f"quote_age={age:.1f}s > {max_age_seconds}s",
                       value=age, threshold=max_age_seconds)


def check_two_sided_book(quote: QuoteSnapshot) -> CheckResult:
    passed = quote.is_two_sided
    return CheckResult("two_sided_book", passed,
                       "" if passed else "one_sided_book")


def check_no_crossed_book(quote: QuoteSnapshot) -> CheckResult:
    if quote.no_bid is None or quote.no_ask is None:
        return CheckResult("no_crossed_book", True, "skipped_one_sided")
    passed = quote.no_bid < quote.no_ask
    return CheckResult("no_crossed_book", passed,
                       "" if passed else f"crossed: no_bid={quote.no_bid} >= no_ask={quote.no_ask}",
                       value=float(quote.no_bid), threshold=float(quote.no_ask))


def check_spread_width(quote: QuoteSnapshot, max_spread_cents: int) -> CheckResult:
    if quote.spread_cents is None:
        return CheckResult("spread_width", False, "no_spread_data")
    passed = quote.spread_cents <= max_spread_cents
    return CheckResult("spread_width", passed,
                       "" if passed else f"spread={quote.spread_cents}c > {max_spread_cents}c",
                       value=float(quote.spread_cents), threshold=float(max_spread_cents))


def check_price_sanity(limit_price_cents: int) -> CheckResult:
    passed = 1 <= limit_price_cents <= 99
    return CheckResult("price_sanity", passed,
                       "" if passed else f"price={limit_price_cents}c outside [1,99]",
                       value=float(limit_price_cents))


def check_size_positive(target_count: int) -> CheckResult:
    passed = target_count > 0
    return CheckResult("size_positive", passed,
                       "" if passed else f"size={target_count} <= 0",
                       value=float(target_count))


def check_balance_sufficient(balance_cents: int, max_cost_cents: int,
                             estimated_fee_cents: int) -> CheckResult:
    total = max_cost_cents + estimated_fee_cents
    passed = balance_cents >= total
    return CheckResult("balance_sufficient", passed,
                       "" if passed else f"balance={balance_cents}c < cost+fee={total}c",
                       value=float(balance_cents), threshold=float(total))


def check_duplicate_ticker(ticker: str, already_submitted: set[str]) -> CheckResult:
    passed = ticker not in already_submitted
    return CheckResult("no_duplicate", passed,
                       "" if passed else f"duplicate_ticker:{ticker}")


def run_all_checks(
    intent: OrderIntent,
    balance_cents: int,
    already_submitted: set[str],
    config: StrategyConfig,
) -> PreOrderCheckSummary:
    """Run all pre-order checks. Fail-closed: any failure blocks the order."""
    summary = PreOrderCheckSummary(intent_id=intent.intent_id, ticker=intent.ticker)

    summary.checks.append(check_quote_freshness(intent.quote, config.stale_quote_max_age_seconds))
    if config.require_two_sided_book:
        summary.checks.append(check_two_sided_book(intent.quote))
    summary.checks.append(check_no_crossed_book(intent.quote))
    summary.checks.append(check_spread_width(intent.quote, config.max_spread_cents))
    summary.checks.append(check_price_sanity(intent.limit_price_cents))
    summary.checks.append(check_size_positive(intent.target_count))
    summary.checks.append(check_balance_sufficient(
        balance_cents, intent.max_cost_cents,
        int(intent.estimated_fee_dollars * 100)))
    summary.checks.append(check_duplicate_ticker(intent.ticker, already_submitted))

    return summary
