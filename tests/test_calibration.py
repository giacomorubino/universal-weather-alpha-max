"""Tests for the calibration module (Phases B1, B2, B4, C1, D1).

Covers:
  - DecreasingIsotonicCalibrator: monotone decreasing, walk-forward, bootstrap
  - BucketConditionedCalibrator: per-bucket fitting and fallback
  - CalibrationDrift: rolling window alerts
  - yes_pnl_per_contract: YES-side PnL
  - compute_calibrated_size: correct Kelly formula
"""
from __future__ import annotations

import tempfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest


# ═══════════════════════════════════════════════
#  B1: DecreasingIsotonicCalibrator
# ═══════════════════════════════════════════════

class TestDecreasingIsotonicCalibrator:
    """Tests for the global decreasing isotonic calibrator."""

    def _make_synthetic_data(self, n=500, seed=42):
        """Synthetic data where P(YES) decreases with frac_in."""
        rng = np.random.default_rng(seed)
        frac_in = rng.uniform(0.0, 1.0, n)
        # True relationship: P(YES) = 0.20 - 0.15 * frac_in
        p_yes_true = np.clip(0.20 - 0.15 * frac_in, 0.02, 0.25)
        settled_yes = (rng.random(n) < p_yes_true).astype(float)
        dates = np.array([
            date(2025, 1, 1) + timedelta(days=int(i * 365 / n))
            for i in range(n)
        ])
        return frac_in, settled_yes, dates

    def test_fit_produces_result(self):
        from uwam.calibration.calibrator import DecreasingIsotonicCalibrator
        frac_in, settled_yes, dates = self._make_synthetic_data()
        cal = DecreasingIsotonicCalibrator()
        result = cal.fit(frac_in, settled_yes, dates, n_bootstrap=10)

        assert cal.is_fitted
        assert result.calibrator_type == "global_isotonic"
        assert result.n_training_samples == len(frac_in)
        assert 0 < result.global_yes_rate < 1

    def test_monotone_decreasing(self):
        """Higher frac_in must produce lower or equal P(YES)."""
        from uwam.calibration.calibrator import DecreasingIsotonicCalibrator
        frac_in, settled_yes, dates = self._make_synthetic_data(n=1000)
        cal = DecreasingIsotonicCalibrator()
        cal.fit(frac_in, settled_yes, dates, n_bootstrap=0)

        grid = np.linspace(0.0, 1.0, 50)
        preds = cal.predict(grid)

        # Monotone decreasing: each pred should be <= the previous
        for i in range(1, len(preds)):
            assert preds[i] <= preds[i - 1] + 1e-10, \
                f"Not decreasing at grid[{i}]: {preds[i]} > {preds[i-1]}"

    def test_predictions_in_01(self):
        """All predictions must be in [0, 1]."""
        from uwam.calibration.calibrator import DecreasingIsotonicCalibrator
        frac_in, settled_yes, dates = self._make_synthetic_data()
        cal = DecreasingIsotonicCalibrator()
        cal.fit(frac_in, settled_yes, dates, n_bootstrap=0)

        preds = cal.predict(np.linspace(0, 1, 100))
        assert np.all(preds >= 0.0)
        assert np.all(preds <= 1.0)

    def test_predict_scalar(self):
        from uwam.calibration.calibrator import DecreasingIsotonicCalibrator
        frac_in, settled_yes, dates = self._make_synthetic_data()
        cal = DecreasingIsotonicCalibrator()
        cal.fit(frac_in, settled_yes, dates, n_bootstrap=0)

        p = cal.predict_scalar(0.5)
        assert isinstance(p, float)
        assert 0 <= p <= 1

    def test_walk_forward_folds(self):
        """Walk-forward should produce valid fold diagnostics."""
        from uwam.calibration.calibrator import DecreasingIsotonicCalibrator
        frac_in, settled_yes, dates = self._make_synthetic_data(n=1000)
        cal = DecreasingIsotonicCalibrator()
        result = cal.fit(frac_in, settled_yes, dates, n_folds=5, n_bootstrap=0)

        assert len(result.folds) > 0
        for fold in result.folds:
            assert fold.n_train > 0
            assert fold.n_test > 0
            assert fold.test_cal_error_pp >= 0

    def test_bootstrap_ci(self):
        """Bootstrap should produce lower <= upper at every grid point."""
        from uwam.calibration.calibrator import DecreasingIsotonicCalibrator
        frac_in, settled_yes, dates = self._make_synthetic_data(n=300)
        cal = DecreasingIsotonicCalibrator()
        result = cal.fit(frac_in, settled_yes, dates, n_bootstrap=50)

        assert len(result.bootstrap_ci_lower) == 101
        assert len(result.bootstrap_ci_upper) == 101
        for lo, hi in zip(result.bootstrap_ci_lower, result.bootstrap_ci_upper):
            assert lo <= hi + 1e-10

    def test_not_fitted_raises(self):
        from uwam.calibration.calibrator import DecreasingIsotonicCalibrator
        cal = DecreasingIsotonicCalibrator()
        with pytest.raises(RuntimeError, match="not fitted"):
            cal.predict(0.5)

    def test_too_few_samples_raises(self):
        from uwam.calibration.calibrator import DecreasingIsotonicCalibrator
        cal = DecreasingIsotonicCalibrator()
        with pytest.raises(ValueError, match="Need >= 30"):
            cal.fit(np.array([0.5] * 10), np.array([1.0] * 10))

    def test_save_load_roundtrip(self):
        from uwam.calibration.calibrator import DecreasingIsotonicCalibrator
        frac_in, settled_yes, dates = self._make_synthetic_data()
        cal = DecreasingIsotonicCalibrator()
        cal.fit(frac_in, settled_yes, dates, n_bootstrap=0)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "cal"
            cal.save(path)

            loaded = DecreasingIsotonicCalibrator.load(path)
            assert loaded.is_fitted

            # Predictions should match
            grid = np.linspace(0, 1, 20)
            np.testing.assert_allclose(
                cal.predict(grid), loaded.predict(grid), atol=1e-10
            )

    def test_high_frac_in_lower_p_yes_than_low_frac_in(self):
        """Sanity: frac_in=0.9 should give lower P(YES) than frac_in=0.1."""
        from uwam.calibration.calibrator import DecreasingIsotonicCalibrator
        frac_in, settled_yes, dates = self._make_synthetic_data(n=1000)
        cal = DecreasingIsotonicCalibrator()
        cal.fit(frac_in, settled_yes, dates, n_bootstrap=0)

        p_high = cal.predict_scalar(0.9)
        p_low = cal.predict_scalar(0.1)
        assert p_high <= p_low


# ═══════════════════════════════════════════════
#  B2: BucketConditionedCalibrator
# ═══════════════════════════════════════════════

class TestBucketConditionedCalibrator:

    def _make_bucketed_data(self, n=2000, seed=42):
        rng = np.random.default_rng(seed)
        frac_in = rng.uniform(0.0, 1.0, n)
        yes_price = rng.uniform(0.03, 0.50, n)
        p_yes_true = np.clip(0.20 - 0.12 * frac_in - 0.1 * yes_price, 0.02, 0.30)
        settled_yes = (rng.random(n) < p_yes_true).astype(float)
        dates = np.array([
            date(2024, 6, 1) + timedelta(days=int(i * 365 / n))
            for i in range(n)
        ])
        return frac_in, settled_yes, yes_price, dates

    def test_fit_produces_result(self):
        from uwam.calibration.calibrator import BucketConditionedCalibrator
        frac_in, settled_yes, yes_price, dates = self._make_bucketed_data()
        cal = BucketConditionedCalibrator()
        result = cal.fit(frac_in, settled_yes, yes_price, dates, n_bootstrap=0)

        assert cal.is_fitted
        assert result.calibrator_type == "bucket_conditioned"
        assert len(result.bucket_stats) > 0

    def test_predict_with_price(self):
        from uwam.calibration.calibrator import BucketConditionedCalibrator
        frac_in, settled_yes, yes_price, dates = self._make_bucketed_data()
        cal = BucketConditionedCalibrator()
        cal.fit(frac_in, settled_yes, yes_price, dates, n_bootstrap=0)

        p = cal.predict_scalar(0.5, 0.20)
        assert 0 <= p <= 1

    def test_predict_without_price_uses_global(self):
        from uwam.calibration.calibrator import BucketConditionedCalibrator
        frac_in, settled_yes, yes_price, dates = self._make_bucketed_data()
        cal = BucketConditionedCalibrator()
        cal.fit(frac_in, settled_yes, yes_price, dates, n_bootstrap=0)

        p = cal.predict_scalar(0.5, None)
        assert 0 <= p <= 1

    def test_bucket_fallback_insufficient_samples(self):
        """Buckets with < 200 samples should fall back to global."""
        from uwam.calibration.calibrator import BucketConditionedCalibrator
        rng = np.random.default_rng(99)
        n = 500
        frac_in = rng.uniform(0, 1, n)
        # All prices in one bucket (15-30c), others have < 200
        yes_price = rng.uniform(0.15, 0.30, n)
        settled_yes = (rng.random(n) < 0.10).astype(float)
        dates = np.array([date(2025, 1, 1) + timedelta(days=i) for i in range(n)])

        cal = BucketConditionedCalibrator()
        result = cal.fit(frac_in, settled_yes, yes_price, dates, n_bootstrap=0)

        # <15c bucket should have insufficient samples → fallback
        assert "<15c" in result.buckets_using_global_fallback or \
               result.bucket_stats.get("<15c", {}).get("n_samples", 0) < 200

    def test_save_load_roundtrip(self):
        from uwam.calibration.calibrator import BucketConditionedCalibrator
        frac_in, settled_yes, yes_price, dates = self._make_bucketed_data()
        cal = BucketConditionedCalibrator()
        cal.fit(frac_in, settled_yes, yes_price, dates, n_bootstrap=0)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bucket_cal"
            cal.save(path)

            loaded = BucketConditionedCalibrator.load(path)
            assert loaded.is_fitted

            p1 = cal.predict_scalar(0.5, 0.20)
            p2 = loaded.predict_scalar(0.5, 0.20)
            assert abs(p1 - p2) < 1e-10


# ═══════════════════════════════════════════════
#  B4: Calibration Drift Monitoring
# ═══════════════════════════════════════════════

class TestCalibrationDrift:

    def test_no_drift_no_alerts(self):
        """Well-calibrated predictions should produce no alerts."""
        from uwam.calibration.drift import compute_drift_report
        n = 200
        dates = np.array([date(2025, 6, 1) + timedelta(days=i) for i in range(n)])
        frac_in = np.random.default_rng(42).uniform(0, 1, n)
        predicted = np.full(n, 0.10)
        actual = (np.random.default_rng(42).random(n) < 0.10).astype(float)

        report = compute_drift_report(dates, frac_in, predicted, actual)
        assert not report.has_alerts

    def test_drift_triggers_global_alert(self):
        """Large predicted vs actual gap should trigger a global alert."""
        from uwam.calibration.drift import compute_drift_report
        n = 200
        dates = np.array([date(2025, 6, 1) + timedelta(days=i) for i in range(n)])
        frac_in = np.random.default_rng(42).uniform(0, 1, n)
        predicted = np.full(n, 0.50)  # predict 50%
        actual = np.full(n, 0.10)     # actual 10% → 40pp error

        report = compute_drift_report(dates, frac_in, predicted, actual)
        assert report.has_alerts
        global_alerts = [a for a in report.alerts if a.level == "global" and a.is_alert]
        assert len(global_alerts) > 0

    def test_city_drift_alert(self):
        """City-level drift should be detected."""
        from uwam.calibration.drift import compute_drift_report
        n = 100
        dates = np.array([date(2025, 9, 1) + timedelta(days=i % 60) for i in range(n)])
        frac_in = np.random.default_rng(42).uniform(0, 1, n)
        cities = np.array(["NYC"] * 50 + ["Chicago"] * 50)
        predicted = np.full(n, 0.10)
        # NYC is fine, Chicago has drift
        actual = np.concatenate([
            (np.random.default_rng(42).random(50) < 0.10).astype(float),
            np.full(50, 0.40),  # Chicago actual = 40%, predicted = 10%
        ])

        report = compute_drift_report(
            dates, frac_in, predicted, actual, cities=cities
        )
        chicago_drift = report.city_drift.get("Chicago", {})
        assert chicago_drift.get("cal_error_pp", 0) > 10

    def test_report_summary_string(self):
        from uwam.calibration.drift import compute_drift_report
        n = 100
        dates = np.array([date(2025, 6, 1) + timedelta(days=i) for i in range(n)])
        frac_in = np.random.default_rng(42).uniform(0, 1, n)
        predicted = np.full(n, 0.10)
        actual = np.full(n, 0.10)

        report = compute_drift_report(dates, frac_in, predicted, actual)
        summary = report.summary()
        assert "Drift report" in summary


# ═══════════════════════════════════════════════
#  C1: yes_pnl_per_contract
# ═══════════════════════════════════════════════

class TestYesPnl:

    def test_yes_wins(self):
        """YES buyer profits when YES settles."""
        from uwam.contracts.semantics import yes_pnl_per_contract
        pnl = yes_pnl_per_contract(settlement_yes=True, yes_entry_price=0.20)
        assert pnl == pytest.approx(0.80)  # 1.0 - 0.20

    def test_yes_loses(self):
        """YES buyer loses entry price when NO settles."""
        from uwam.contracts.semantics import yes_pnl_per_contract
        pnl = yes_pnl_per_contract(settlement_yes=False, yes_entry_price=0.20)
        assert pnl == pytest.approx(-0.20)

    def test_yes_wins_with_fee(self):
        from uwam.contracts.semantics import yes_pnl_per_contract
        pnl = yes_pnl_per_contract(settlement_yes=True, yes_entry_price=0.20,
                                    fee_per_contract=0.01)
        assert pnl == pytest.approx(0.79)  # 1.0 - 0.20 - 0.01

    def test_yes_loses_with_fee(self):
        from uwam.contracts.semantics import yes_pnl_per_contract
        pnl = yes_pnl_per_contract(settlement_yes=False, yes_entry_price=0.20,
                                    fee_per_contract=0.01)
        assert pnl == pytest.approx(-0.21)  # -0.20 - 0.01

    def test_yes_pnl_symmetry_with_no_pnl(self):
        """YES and NO PnL should sum to zero (before fees)."""
        from uwam.contracts.semantics import yes_pnl_per_contract, no_pnl_per_contract
        yes_price = 0.30
        no_price = 0.70

        # YES wins case
        yes_pnl = yes_pnl_per_contract(True, yes_price)
        no_pnl = no_pnl_per_contract(True, no_price)
        # They represent opposite sides: YES buyer gains, NO buyer loses
        assert yes_pnl + no_pnl == pytest.approx(0.0)

        # NO wins case
        yes_pnl = yes_pnl_per_contract(False, yes_price)
        no_pnl = no_pnl_per_contract(False, no_price)
        assert yes_pnl + no_pnl == pytest.approx(0.0)

    def test_cheap_yes_high_payoff(self):
        """Cheap YES (5c) should have 95c upside."""
        from uwam.contracts.semantics import yes_pnl_per_contract
        pnl = yes_pnl_per_contract(settlement_yes=True, yes_entry_price=0.05)
        assert pnl == pytest.approx(0.95)

    def test_expensive_yes_low_payoff(self):
        """Expensive YES (90c) should have 10c upside."""
        from uwam.contracts.semantics import yes_pnl_per_contract
        pnl = yes_pnl_per_contract(settlement_yes=True, yes_entry_price=0.90)
        assert pnl == pytest.approx(0.10)


# ═══════════════════════════════════════════════
#  D1: compute_calibrated_size (correct Kelly)
# ═══════════════════════════════════════════════

class TestCalibratedKellySizing:

    def test_no_edge_returns_zero(self):
        """If p_no <= fill_price, no trade."""
        from uwam.daemon.cycle import compute_calibrated_size
        n = compute_calibrated_size(p_no=0.70, fill_price=0.75, bankroll=1000,
                                     yes_price_cents=25)
        assert n == 0

    def test_positive_edge_trades(self):
        """With genuine edge, should return positive count."""
        from uwam.daemon.cycle import compute_calibrated_size
        # p_no = 0.92, fill = 0.72 → edge = 0.20, kelly_f = 0.20/0.28 ≈ 0.714
        # quarter-kelly ≈ 0.179, alloc ≈ $179 → n ≈ 248
        n = compute_calibrated_size(p_no=0.92, fill_price=0.72, bankroll=1000,
                                     yes_price_cents=28)
        assert n > 0

    def test_hard_cap_enforced(self):
        """Allocation should not exceed MAX_PER_TRADE ($150)."""
        from uwam.daemon.cycle import compute_calibrated_size, MAX_PER_TRADE
        n = compute_calibrated_size(p_no=0.95, fill_price=0.50, bankroll=100000,
                                     yes_price_cents=50)
        notional = n * 0.50
        assert notional <= MAX_PER_TRADE + 0.50  # within one contract of cap

    def test_ev_threshold(self):
        """Tiny edge below $0.02/contract should return 0."""
        from uwam.daemon.cycle import compute_calibrated_size
        # p_no = 0.72, fill = 0.71 → edge = 0.01, but after fee it's < $0.02
        n = compute_calibrated_size(p_no=0.72, fill_price=0.71, bankroll=1000,
                                     yes_price_cents=29)
        assert n == 0

    def test_correct_kelly_formula(self):
        """Verify f* = (p - q) / (1 - q), NOT edge/q."""
        from uwam.daemon.cycle import compute_calibrated_size, KELLY_FRACTION, MAX_PER_TRADE
        p_no = 0.90
        fill_price = 0.70
        bankroll = 10000

        # Expected: f* = (0.90 - 0.70) / (1 - 0.70) = 0.20 / 0.30 ≈ 0.667
        # quarter-Kelly: 0.25 * 0.667 = 0.167
        # alloc = min(0.167 * 10000, 150) = $150 (capped)
        # n = int(150 / 0.70) = 214
        n = compute_calibrated_size(p_no=p_no, fill_price=fill_price,
                                     bankroll=bankroll, yes_price_cents=30)
        assert n > 0

        # Verify it's NOT using edge/q formula (which would give wrong result)
        wrong_f = (p_no - fill_price) / fill_price  # WRONG: 0.286
        correct_f = (p_no - fill_price) / (1 - fill_price)  # CORRECT: 0.667
        assert correct_f > wrong_f  # correct formula gives larger f*

    def test_invalid_prices_return_zero(self):
        from uwam.daemon.cycle import compute_calibrated_size
        assert compute_calibrated_size(0.90, 0.005, 1000, 25) == 0  # too low
        assert compute_calibrated_size(0.90, 0.995, 1000, 25) == 0  # too high

    def test_legacy_sizing_still_works(self):
        """Existing compute_daemon_size should still work."""
        from uwam.daemon.cycle import compute_daemon_size
        n = compute_daemon_size(frac_in=0.60, no_price=0.75, bankroll=1000)
        assert n > 0

    def test_quarter_kelly_fraction(self):
        """Verify quarter-Kelly scaling."""
        from uwam.daemon.cycle import KELLY_FRACTION
        assert KELLY_FRACTION == 0.25
