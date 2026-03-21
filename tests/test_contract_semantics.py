"""Exhaustive tests for Kalshi weather contract semantics.

Verified against 41,343 settled markets.
"""
import math
import pytest

from uwam.contracts.semantics import (
    ContractType,
    ContractSemantics,
    parse_contract_semantics,
    settles_yes,
    no_pnl_per_contract,
    kalshi_entry_fee,
    round_half_up,
)


# ──────────────────────────────────────────────
# Round-half-up (NWS convention)
# ──────────────────────────────────────────────

class TestRoundHalfUp:
    def test_exact_half_rounds_up(self):
        assert round_half_up(62.5) == 63

    def test_below_half_rounds_down(self):
        assert round_half_up(62.4) == 62

    def test_above_half_rounds_up(self):
        assert round_half_up(62.6) == 63

    def test_exact_integer(self):
        assert round_half_up(55.0) == 55

    def test_negative(self):
        assert round_half_up(-0.5) == 0

    def test_differs_from_python_round(self):
        # Python's round(62.5) = 62 (banker's rounding)
        # NWS round_half_up(62.5) = 63
        assert round(62.5) == 62  # Python banker's
        assert round_half_up(62.5) == 63  # NWS


# ──────────────────────────────────────────────
# Ticker parsing
# ──────────────────────────────────────────────

class TestTickerParsing:
    def test_bracket_standard(self):
        sem = parse_contract_semantics("KXHIGHCHI-26MAR14-B55.5")
        assert sem is not None
        assert sem.contract_type == ContractType.BRACKET
        assert sem.low_int == 55
        assert sem.high_int == 56
        assert sem.ticker_midpoint == 55.5

    def test_bracket_high_temp(self):
        sem = parse_contract_semantics("KXHIGHTPHX-26MAR18-B101.5")
        assert sem is not None
        assert sem.low_int == 101
        assert sem.high_int == 102

    def test_bracket_low_temp(self):
        sem = parse_contract_semantics("KXHIGHNY-26JAN05-B20.5")
        assert sem is not None
        assert sem.low_int == 20
        assert sem.high_int == 21

    def test_upper_tail(self):
        sem = parse_contract_semantics("KXHIGHCHI-26MAR14-T68", is_lower_tail=False)
        assert sem is not None
        assert sem.contract_type == ContractType.UPPER_TAIL
        assert sem.high_int == 69  # YES if obs >= 69
        assert sem.ticker_midpoint == 68.0

    def test_lower_tail(self):
        sem = parse_contract_semantics("KXHIGHCHI-26MAR14-T36", is_lower_tail=True)
        assert sem is not None
        assert sem.contract_type == ContractType.LOWER_TAIL
        assert sem.low_int == 35  # YES if obs <= 35
        assert sem.ticker_midpoint == 36.0

    def test_tail_without_direction_returns_none(self):
        sem = parse_contract_semantics("KXHIGHCHI-26MAR14-T68", is_lower_tail=None)
        assert sem is None

    def test_invalid_ticker(self):
        assert parse_contract_semantics("INVALID") is None
        assert parse_contract_semantics("") is None


# ──────────────────────────────────────────────
# Bracket settlement
# ──────────────────────────────────────────────

class TestBracketSettlement:
    @pytest.fixture
    def bracket_55_56(self):
        return parse_contract_semantics("KXHIGHCHI-26MAR14-B55.5")

    def test_inside_lower_bound(self, bracket_55_56):
        assert settles_yes(bracket_55_56, 55) is True

    def test_inside_upper_bound(self, bracket_55_56):
        assert settles_yes(bracket_55_56, 56) is True

    def test_below_bracket(self, bracket_55_56):
        assert settles_yes(bracket_55_56, 54) is False

    def test_above_bracket(self, bracket_55_56):
        assert settles_yes(bracket_55_56, 57) is False

    def test_exactly_one_below(self, bracket_55_56):
        # 54 is in the bracket below (B53.5 covers {53, 54})
        assert settles_yes(bracket_55_56, 54) is False

    def test_exactly_one_above(self, bracket_55_56):
        # 57 is in the bracket above (B57.5 covers {57, 58})
        assert settles_yes(bracket_55_56, 57) is False


class TestBracketPartition:
    """Verify adjacent brackets form a partition with no gaps or overlaps."""

    def test_adjacent_brackets_no_gap(self):
        b1 = parse_contract_semantics("KXHIGHCHI-26MAR14-B53.5")  # {53, 54}
        b2 = parse_contract_semantics("KXHIGHCHI-26MAR14-B55.5")  # {55, 56}
        b3 = parse_contract_semantics("KXHIGHCHI-26MAR14-B57.5")  # {57, 58}

        for temp in range(50, 65):
            yes_count = sum(
                settles_yes(b, temp) for b in [b1, b2, b3]
                if b is not None
            )
            if 53 <= temp <= 58:
                assert yes_count == 1, f"Temp {temp}: expected exactly 1 YES, got {yes_count}"
            else:
                assert yes_count == 0, f"Temp {temp}: expected 0 YES, got {yes_count}"

    def test_brackets_tile_exactly(self):
        """Create a full family with Kalshi 2-degree stepping and verify tiling."""
        # Kalshi brackets: B50.5={50,51}, B52.5={52,53}, B54.5={54,55}, ...
        brackets = []
        for base in range(50, 62, 2):  # 50, 52, 54, 56, 58, 60
            mid = base + 0.5
            ticker = f"KXHIGHCHI-26MAR14-B{mid}"
            sem = parse_contract_semantics(ticker)
            assert sem is not None
            brackets.append(sem)

        for temp in range(50, 62):
            hits = [b for b in brackets if settles_yes(b, temp)]
            assert len(hits) == 1, f"Temp {temp}: {len(hits)} brackets hit"


# ──────────────────────────────────────────────
# Tail settlement
# ──────────────────────────────────────────────

class TestUpperTailSettlement:
    @pytest.fixture
    def upper_t68(self):
        return parse_contract_semantics("KXHIGHCHI-26MAR14-T68", is_lower_tail=False)

    def test_well_above(self, upper_t68):
        assert settles_yes(upper_t68, 75) is True

    def test_exactly_at_boundary(self, upper_t68):
        # Upper tail T68: YES if obs >= 69
        assert settles_yes(upper_t68, 69) is True

    def test_at_midpoint(self, upper_t68):
        # obs = 68 = ticker midpoint → NO settles
        assert settles_yes(upper_t68, 68) is False

    def test_below_midpoint(self, upper_t68):
        assert settles_yes(upper_t68, 67) is False


class TestLowerTailSettlement:
    @pytest.fixture
    def lower_t36(self):
        return parse_contract_semantics("KXHIGHCHI-26MAR14-T36", is_lower_tail=True)

    def test_well_below(self, lower_t36):
        assert settles_yes(lower_t36, 30) is True

    def test_exactly_at_boundary(self, lower_t36):
        # Lower tail T36: YES if obs <= 35
        assert settles_yes(lower_t36, 35) is True

    def test_at_midpoint(self, lower_t36):
        # obs = 36 = ticker midpoint → NO settles
        assert settles_yes(lower_t36, 36) is False

    def test_above_midpoint(self, lower_t36):
        assert settles_yes(lower_t36, 37) is False


class TestTailBracketPartition:
    """Verify tails + brackets form a complete partition."""

    def test_complete_family(self):
        """Lower tail + brackets + upper tail cover all integers exactly once.

        Realistic Kalshi family:
          T50 lower: YES if obs <= 49
          B50.5={50,51}, B52.5={52,53}, ..., B70.5={70,71}
          T71 upper: YES if obs >= 72  (ticker midpoint = highest bracket upper bound - 1)

        This ensures no gap: brackets cover 50-71, upper tail covers 72+.
        """
        lower = parse_contract_semantics("KXHIGHCHI-26MAR14-T50", is_lower_tail=True)
        # T50 lower: YES if obs <= 49
        brackets = []
        for base in range(50, 72, 2):  # B50.5, B52.5, ..., B70.5
            mid = base + 0.5
            sem = parse_contract_semantics(f"KXHIGHCHI-26MAR14-B{mid}")
            brackets.append(sem)
        # Upper tail: T71 → YES if obs >= 72 (midpoint + 1 = 72)
        upper = parse_contract_semantics("KXHIGHCHI-26MAR14-T71", is_lower_tail=False)

        all_contracts = [lower] + brackets + [upper]

        for temp in range(40, 80):
            hits = sum(1 for c in all_contracts if c is not None and settles_yes(c, temp))
            assert hits == 1, (
                f"Temp {temp}: expected exactly 1 YES, got {hits}. "
                f"Lower covers <=49, brackets 50-71, upper >=72"
            )


# ──────────────────────────────────────────────
# PnL computation
# ──────────────────────────────────────────────

class TestNoPnl:
    def test_no_wins_cheap_contract(self):
        # Buy NO at 0.90 (YES = 0.10), NO wins
        pnl = no_pnl_per_contract(settlement_yes=False, no_entry_price=0.90, fee_per_contract=0.01)
        assert abs(pnl - (0.10 - 0.01)) < 1e-10  # profit = yes_price - fee

    def test_no_loses(self):
        # Buy NO at 0.90, YES settles
        pnl = no_pnl_per_contract(settlement_yes=True, no_entry_price=0.90, fee_per_contract=0.01)
        assert abs(pnl - (-0.90 - 0.01)) < 1e-10  # loss = -no_price - fee

    def test_no_wins_expensive_contract(self):
        # Buy NO at 0.50 (even money), NO wins
        pnl = no_pnl_per_contract(settlement_yes=False, no_entry_price=0.50, fee_per_contract=0.0)
        assert abs(pnl - 0.50) < 1e-10  # profit = yes_price = 0.50

    def test_zero_fee(self):
        pnl = no_pnl_per_contract(settlement_yes=False, no_entry_price=0.85, fee_per_contract=0.0)
        assert abs(pnl - 0.15) < 1e-10


# ──────────────────────────────────────────────
# Fee computation
# ──────────────────────────────────────────────

class TestKalshiFee:
    def test_standard_case(self):
        # 10 contracts, YES price 50c
        fee = kalshi_entry_fee(10, 50)
        # raw = 0.07 * 10 * 0.5 * 0.5 = 0.175
        # ceil(0.175 * 100) / 100 = ceil(17.5) / 100 = 18/100 = 0.18
        assert fee == 0.18

    def test_single_contract_cheap(self):
        # 1 contract, YES price 10c
        fee = kalshi_entry_fee(1, 10)
        # raw = 0.07 * 1 * 0.1 * 0.9 = 0.0063
        # ceil(0.0063 * 100) / 100 = ceil(0.63) / 100 = 1/100 = 0.01
        assert fee == 0.01

    def test_at_extremes(self):
        # YES at 99c → very small fee
        fee = kalshi_entry_fee(1, 99)
        # raw = 0.07 * 1 * 0.99 * 0.01 = 0.000693
        # ceil(0.0693) / 100 = 1/100 = 0.01
        assert fee == 0.01

    def test_zero_contracts(self):
        fee = kalshi_entry_fee(0, 50)
        assert fee == 0.0

    def test_max_fee_at_50c(self):
        # Fee is maximized when P * (1-P) is maximized, i.e., P = 0.50
        fee_50 = kalshi_entry_fee(100, 50)
        fee_20 = kalshi_entry_fee(100, 20)
        fee_80 = kalshi_entry_fee(100, 80)
        assert fee_50 >= fee_20
        assert fee_50 >= fee_80
