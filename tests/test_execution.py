"""Tests for V1 execution layer."""
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from uwam.config.strategy import StrategyConfig
from uwam.execution.order_intent import OrderIntent, QuoteSnapshot, ScoreSnapshot
from uwam.execution.order_state import (
    OrderRecord, OrderStateMachine, OrderStatus, TERMINAL_STATES,
)
from uwam.execution.market_checks import (
    check_quote_freshness, check_two_sided_book, check_no_crossed_book,
    check_spread_width, check_price_sanity, check_size_positive,
    check_balance_sufficient, check_duplicate_ticker, run_all_checks,
)


def _now_utc():
    return datetime.now(ZoneInfo("UTC"))


def _make_quote(yes_bid=40, yes_ask=45, price_source="orderbook",
                ts=None) -> QuoteSnapshot:
    ts = ts or _now_utc()
    no_bid = (100 - yes_ask) if yes_ask is not None else None
    no_ask = (100 - yes_bid) if yes_bid is not None else None
    spread = (no_ask - no_bid) if (no_ask is not None and no_bid is not None) else None
    return QuoteSnapshot(
        ticker="TEST-26MAR16-B60.5",
        snapshot_ts_utc=ts,
        yes_bid=yes_bid, yes_ask=yes_ask,
        no_bid=no_bid, no_ask=no_ask,
        spread_cents=spread,
        price_source=price_source,
    )


def _make_score(frac_in=0.35) -> ScoreSnapshot:
    return ScoreSnapshot(
        score=frac_in, score_name="frac_in",
        frac_in=frac_in, frac_above=0.4, frac_below=0.25,
        ens_mean=62.0, ens_std=2.5, n_members=50,
    )


def _make_intent(quote=None, score=None, count=10, price_cents=60) -> OrderIntent:
    return OrderIntent.create(
        cycle_id="test-cycle",
        ticker="TEST-26MAR16-B60.5",
        city="NYC",
        event_date="2026-03-16",
        target_count=count,
        limit_price_cents=price_cents,
        estimated_fee_dollars=0.50,
        quote=quote or _make_quote(),
        score=score or _make_score(),
        strategy_name="frac_in_v3",
        strategy_version="1.0.0",
        deployment_mode="shadow",
    )


# ── OrderState tests ──

class TestOrderStateMachine:

    def test_created_to_submitted(self):
        record = OrderRecord.from_intent(_make_intent())
        sm = OrderStateMachine(record)
        assert record.status == OrderStatus.CREATED
        sm.mark_submitted("oid-123")
        assert record.status == OrderStatus.SUBMITTED
        assert record.exchange_order_id == "oid-123"

    def test_submitted_to_filled(self):
        record = OrderRecord.from_intent(_make_intent())
        sm = OrderStateMachine(record)
        sm.mark_submitted("oid-123")
        sm.mark_filled(10, 58)
        assert record.status == OrderStatus.FILLED
        assert record.fill_count == 10
        assert record.fill_price_cents == 58

    def test_submitted_to_rejected(self):
        record = OrderRecord.from_intent(_make_intent())
        sm = OrderStateMachine(record)
        sm.mark_submitted("oid-123")
        sm.mark_rejected("insufficient_balance")
        assert record.status == OrderStatus.REJECTED

    def test_created_to_cancelled(self):
        record = OrderRecord.from_intent(_make_intent())
        sm = OrderStateMachine(record)
        sm.mark_cancelled("safety_check_failed")
        assert record.status == OrderStatus.CANCELLED

    def test_terminal_states_cannot_transition(self):
        record = OrderRecord.from_intent(_make_intent())
        sm = OrderStateMachine(record)
        sm.mark_cancelled("test")
        assert sm.is_terminal
        # Further transitions should force FAILED
        sm.mark_failed("should_not_happen")
        # Still terminal (CANCELLED is already terminal)
        assert record.status == OrderStatus.CANCELLED

    def test_transitions_logged(self):
        record = OrderRecord.from_intent(_make_intent())
        sm = OrderStateMachine(record)
        sm.mark_submitted("oid")
        sm.mark_filled(5, 60)
        assert len(record.transitions) == 2
        assert record.transitions[0]["from"] == "CREATED"
        assert record.transitions[0]["to"] == "SUBMITTED"
        assert record.transitions[1]["to"] == "FILLED"

    def test_all_terminal_states(self):
        for status in TERMINAL_STATES:
            assert status in {OrderStatus.FILLED, OrderStatus.REJECTED,
                              OrderStatus.CANCELLED, OrderStatus.FAILED}


# ── Market checks tests ──

class TestMarketChecks:

    def test_quote_freshness_pass(self):
        quote = _make_quote()
        result = check_quote_freshness(quote, 60.0)
        assert result.passed

    def test_quote_freshness_fail(self):
        old_ts = _now_utc() - timedelta(seconds=120)
        quote = _make_quote(ts=old_ts)
        result = check_quote_freshness(quote, 60.0)
        assert not result.passed

    def test_two_sided_pass(self):
        quote = _make_quote(yes_bid=40, yes_ask=45)
        assert check_two_sided_book(quote).passed

    def test_two_sided_fail(self):
        quote = _make_quote(yes_bid=None, yes_ask=45)
        assert not check_two_sided_book(quote).passed

    def test_crossed_book_fail(self):
        # no_bid=60, no_ask=55 → crossed (bid > ask)
        quote = _make_quote(yes_bid=45, yes_ask=40)
        result = check_no_crossed_book(quote)
        assert not result.passed

    def test_crossed_book_pass(self):
        quote = _make_quote(yes_bid=40, yes_ask=45)
        result = check_no_crossed_book(quote)
        assert result.passed

    def test_spread_pass(self):
        quote = _make_quote(yes_bid=40, yes_ask=45)  # spread = 5
        result = check_spread_width(quote, 10)
        assert result.passed

    def test_spread_fail(self):
        quote = _make_quote(yes_bid=30, yes_ask=50)  # spread = 20
        result = check_spread_width(quote, 10)
        assert not result.passed

    def test_price_sanity_pass(self):
        assert check_price_sanity(60).passed
        assert check_price_sanity(1).passed
        assert check_price_sanity(99).passed

    def test_price_sanity_fail(self):
        assert not check_price_sanity(0).passed
        assert not check_price_sanity(100).passed

    def test_size_positive(self):
        assert check_size_positive(10).passed
        assert not check_size_positive(0).passed

    def test_balance_sufficient_pass(self):
        result = check_balance_sufficient(10000, 600, 50)
        assert result.passed

    def test_balance_sufficient_fail(self):
        result = check_balance_sufficient(500, 600, 50)
        assert not result.passed

    def test_duplicate_ticker(self):
        assert check_duplicate_ticker("A", {"B", "C"}).passed
        assert not check_duplicate_ticker("A", {"A", "B"}).passed

    def test_run_all_checks_pass(self):
        intent = _make_intent()
        config = StrategyConfig()
        summary = run_all_checks(intent, 99999, set(), config)
        assert summary.all_passed

    def test_run_all_checks_fail_stale(self):
        old_ts = _now_utc() - timedelta(seconds=120)
        intent = _make_intent(quote=_make_quote(ts=old_ts))
        config = StrategyConfig()
        summary = run_all_checks(intent, 99999, set(), config)
        assert not summary.all_passed
        assert "quote_age" in summary.blocking_reason


# ── OrderIntent tests ──

class TestOrderIntent:

    def test_create_factory(self):
        intent = _make_intent(count=15, price_cents=72)
        assert intent.target_count == 15
        assert intent.limit_price_cents == 72
        assert intent.max_cost_cents == 15 * 72
        assert intent.side == "no"
        assert intent.action == "buy"

    def test_intent_immutable(self):
        intent = _make_intent()
        with pytest.raises(AttributeError):
            intent.ticker = "changed"

    def test_quote_two_sided(self):
        q = _make_quote(yes_bid=40, yes_ask=45)
        assert q.is_two_sided
        q2 = _make_quote(yes_bid=None, yes_ask=45)
        assert not q2.is_two_sided

    def test_quote_staleness(self):
        fresh = _make_quote()
        assert not fresh.is_stale(60.0)
        old = _make_quote(ts=_now_utc() - timedelta(seconds=120))
        assert old.is_stale(60.0)
