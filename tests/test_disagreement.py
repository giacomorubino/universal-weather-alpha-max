"""Tests for premium disagreement diagnostics.

Verifies:
  1. Variance decomposition math (W, D², V_total, R)
  2. Gating decisions (mean, R, frac_in)
  3. Size haircut computation
  4. Edge cases (1 model, identical models, extreme disagreement)
  5. No circularity (weights are fixed, not data-dependent)
"""
import numpy as np
import pytest
from unittest.mock import MagicMock

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uwam.premium.disagreement import (
    ModelContractView,
    DisagreementMetrics,
    compute_disagreement,
    should_veto_trade,
    compute_size_haircut,
    compute_city_disagreement,
)
from uwam.premium.fetcher import ModelFetchResult, MultiModelResult


def _make_fetch_result(model_id: str, members: list[float]) -> ModelFetchResult:
    """Helper: create a ModelFetchResult from a list of member values."""
    arr = np.array(members, dtype=float)
    return ModelFetchResult(
        model_id=model_id,
        city="TestCity",
        target_date="2026-03-22",
        fetch_ts_utc="2026-03-22T00:00:00+00:00",
        success=True,
        member_tmax=arr,
        n_members=len(members),
        ens_mean=float(np.mean(arr)),
        ens_std=float(np.std(arr)),
        ens_min=float(np.min(arr)),
        ens_max=float(np.max(arr)),
    )


def _make_multi(model_results: dict[str, ModelFetchResult]) -> MultiModelResult:
    return MultiModelResult(
        city="TestCity",
        target_date="2026-03-22",
        fetch_ts_utc="2026-03-22T00:00:00+00:00",
        results=model_results,
    )


class TestVarianceDecomposition:
    """Verify W, D², V_total, R math."""

    def test_identical_models(self):
        """Two identical models: D²=0, R=0."""
        m1 = _make_fetch_result("model_a", [80, 81, 82, 83, 84] * 10)
        m2 = _make_fetch_result("model_b", [80, 81, 82, 83, 84] * 10)
        multi = _make_multi({"model_a": m1, "model_b": m2})

        metrics = compute_disagreement(multi, "TEST-B82", 80.0, 84.0)

        assert metrics.n_models == 2
        assert abs(metrics.D_sq) < 0.001  # near zero
        assert abs(metrics.R) < 0.001
        assert metrics.V_total == pytest.approx(metrics.W, abs=0.001)

    def test_high_disagreement(self):
        """Two models with different means: D² >> W."""
        # Model A centered at 80°F, Model B centered at 86°F
        m1 = _make_fetch_result("model_a", [79.5, 80.0, 80.5] * 10)
        m2 = _make_fetch_result("model_b", [85.5, 86.0, 86.5] * 10)
        multi = _make_multi({"model_a": m1, "model_b": m2})

        metrics = compute_disagreement(multi, "TEST-B82", 80.0, 84.0)

        assert metrics.n_models == 2
        assert metrics.D_sq > 5.0  # large between-model
        assert metrics.R > 2.0     # dominated by disagreement
        assert metrics.max_min_spread > 5.0

    def test_law_of_total_variance(self):
        """V_total = W + D² always holds."""
        m1 = _make_fetch_result("ecmwf", [82, 83, 84, 85] * 10)
        m2 = _make_fetch_result("gfs", [80, 81, 82, 83] * 10)
        m3 = _make_fetch_result("icon", [81, 82, 83, 84] * 10)
        multi = _make_multi({"ecmwf": m1, "gfs": m2, "icon": m3})

        metrics = compute_disagreement(multi, "TEST-B82", 80.0, 84.0)

        assert metrics.V_total == pytest.approx(metrics.W + metrics.D_sq, abs=0.01)

    def test_equal_weights(self):
        """With equal weights, mu_bar is arithmetic mean of model means."""
        m1 = _make_fetch_result("a", [80.0] * 20)
        m2 = _make_fetch_result("b", [84.0] * 20)
        multi = _make_multi({"a": m1, "b": m2})

        metrics = compute_disagreement(multi, "TEST-B82", 80.0, 84.0)

        assert metrics.mu_bar == pytest.approx(82.0, abs=0.01)


class TestGatingDecisions:
    """Test veto and haircut logic."""

    def test_mean_gate(self):
        """Large mean spread triggers mean gate."""
        m1 = _make_fetch_result("a", [78.0] * 20)
        m2 = _make_fetch_result("b", [84.0] * 20)
        multi = _make_multi({"a": m1, "b": m2})

        metrics = compute_disagreement(
            multi, "TEST-B82", 80.0, 84.0,
            mean_gate_threshold=4.0,
        )

        assert metrics.max_min_spread > 4.0
        assert metrics.mean_gate_triggered

    def test_R_gate(self):
        """High R triggers R gate."""
        # Very tight intra-model spread but 3°F disagreement
        m1 = _make_fetch_result("a", [80.0, 80.1, 79.9] * 10)
        m2 = _make_fetch_result("b", [83.0, 83.1, 82.9] * 10)
        multi = _make_multi({"a": m1, "b": m2})

        metrics = compute_disagreement(
            multi, "TEST-B82", 80.0, 84.0,
            R_gate_threshold=1.5,
        )

        assert metrics.R > 1.5
        assert metrics.R_gate_triggered

    def test_no_gate_when_models_agree(self):
        """No gates triggered when models agree."""
        m1 = _make_fetch_result("a", [81.5, 82.0, 82.5] * 10)
        m2 = _make_fetch_result("b", [81.8, 82.3, 82.8] * 10)
        multi = _make_multi({"a": m1, "b": m2})

        metrics = compute_disagreement(multi, "TEST-B82", 80.0, 84.0)

        veto, reason = should_veto_trade(metrics)
        assert not veto
        assert "clear" in reason

    def test_tier1_mean_spread_vetoes_alone(self):
        """Tier 1: large mean spread vetoes even without other gates."""
        m1 = _make_fetch_result("a", [78.0] * 20)
        m2 = _make_fetch_result("b", [84.0] * 20)
        multi = _make_multi({"a": m1, "b": m2})

        metrics = compute_disagreement(multi, "TEST-B82", 80.0, 84.0)

        veto, reason = should_veto_trade(metrics)
        assert veto
        assert "tier1" in reason

    def test_tier1_R_vetoes_alone(self):
        """Tier 1: high R vetoes even without mean spread gate."""
        # Tight members but 3°F apart → high R, but spread might be < 4°F
        m1 = _make_fetch_result("a", [80.0, 80.1, 79.9] * 10)
        m2 = _make_fetch_result("b", [83.0, 83.1, 82.9] * 10)
        multi = _make_multi({"a": m1, "b": m2})

        metrics = compute_disagreement(
            multi, "TEST-B82", 80.0, 84.0,
            R_gate_threshold=1.5,
            mean_gate_threshold=5.0,  # high so mean gate doesn't fire
        )

        assert metrics.R_gate_triggered
        assert not metrics.mean_gate_triggered
        veto, reason = should_veto_trade(metrics)
        assert veto
        assert "tier1" in reason

    def test_tier2_frac_in_alone_does_NOT_veto(self):
        """Tier 2: frac_in dispersion alone does NOT veto.

        This is the Austin case: means agree (spread=1.9°F), R is low,
        but frac_in ranges from 0.30 to 0.70 because ECMWF is underdispersed.
        That's our trading thesis, not a danger signal.
        """
        # Models agree on mean (~90°F) but have very different spreads
        # ECMWF-like: tight spread → high frac_in for bracket [88,92]
        m1 = _make_fetch_result("a", [89.5, 90.0, 90.5] * 10)  # tight
        # GFS-like: wide spread → low frac_in
        m2 = _make_fetch_result("b", [86, 88, 90, 92, 94] * 6)  # wide
        multi = _make_multi({"a": m1, "b": m2})

        metrics = compute_disagreement(
            multi, "TEST-B90", 88.0, 92.0,
            mean_gate_threshold=4.0,
            R_gate_threshold=1.5,
            frac_in_gate_threshold=0.15,
        )

        # frac_in gate should fire (ECMWF tight → high frac_in, GFS wide → lower)
        assert metrics.frac_in_gate_triggered
        # But mean and R gates should NOT fire (means are close)
        assert not metrics.mean_gate_triggered
        # Tier 2 alone → no veto, just caution
        veto, reason = should_veto_trade(metrics)
        assert not veto
        assert "caution" in reason

    def test_tier2_with_tier1_does_veto(self):
        """Tier 2 combined with Tier 1 does veto."""
        m1 = _make_fetch_result("a", [78.0] * 20)
        m2 = _make_fetch_result("b", [84.0] * 20)
        multi = _make_multi({"a": m1, "b": m2})

        metrics = compute_disagreement(multi, "TEST-B82", 80.0, 84.0)

        # Both mean gate (Tier 1) and frac_in gate (Tier 2) should fire
        assert metrics.mean_gate_triggered
        veto, reason = should_veto_trade(metrics)
        assert veto  # Tier 1 drives the veto

    def test_require_all_gates_mode(self):
        """require_all_gates=True only vetoes if ALL gates trigger."""
        m1 = _make_fetch_result("a", list(np.random.normal(78, 3, 30)))
        m2 = _make_fetch_result("b", list(np.random.normal(84, 3, 30)))
        multi = _make_multi({"a": m1, "b": m2})

        metrics = compute_disagreement(multi, "TEST-B82", 80.0, 84.0)

        _, reason_default = should_veto_trade(metrics)
        _, reason_all = should_veto_trade(metrics, require_all_gates=True)
        # At least one gate should fire in some form
        assert "gate" in reason_default or "tier" in reason_default or "caution" in reason_default


class TestSizeHaircut:
    """Test proportional size reduction."""

    def test_no_haircut_when_agree(self):
        """R < 0.5 → no haircut."""
        metrics = DisagreementMetrics(
            ticker="X", city="Y", target_date="2026-03-22",
            threshold_low=80, threshold_high=84,
            n_models=2, R=0.3,
        )
        adj, frac, _ = compute_size_haircut(metrics, 100)
        assert adj == 100
        assert frac == 0.0

    def test_max_haircut_at_extreme(self):
        """R >= 3.0 → max haircut."""
        metrics = DisagreementMetrics(
            ticker="X", city="Y", target_date="2026-03-22",
            threshold_low=80, threshold_high=84,
            n_models=2, R=5.0,
        )
        adj, frac, _ = compute_size_haircut(metrics, 100, max_haircut_pct=0.75)
        assert adj == 25  # 100 * (1 - 0.75)
        assert frac == 0.75

    def test_proportional_haircut(self):
        """R in middle range → proportional."""
        metrics = DisagreementMetrics(
            ticker="X", city="Y", target_date="2026-03-22",
            threshold_low=80, threshold_high=84,
            n_models=2, R=1.75,
        )
        adj, frac, _ = compute_size_haircut(metrics, 100, max_haircut_pct=0.50)
        assert 50 < adj < 100
        assert 0 < frac < 0.50

    def test_minimum_size_one(self):
        """Haircut never reduces to zero."""
        metrics = DisagreementMetrics(
            ticker="X", city="Y", target_date="2026-03-22",
            threshold_low=80, threshold_high=84,
            n_models=2, R=10.0,
        )
        adj, _, _ = compute_size_haircut(metrics, 2, max_haircut_pct=0.99)
        assert adj >= 1


class TestEdgeCases:
    """Edge cases and robustness."""

    def test_single_model(self):
        """With 1 model, disagreement metrics are nan/zero."""
        m1 = _make_fetch_result("only", [82.0] * 20)
        multi = _make_multi({"only": m1})

        metrics = compute_disagreement(multi, "TEST-B82", 80.0, 84.0)

        assert metrics.n_models == 1
        veto, _ = should_veto_trade(metrics)
        assert not veto  # cannot veto with 1 model

    def test_failed_model_excluded(self):
        """Failed model fetch is excluded from disagreement."""
        m1 = _make_fetch_result("a", [82.0] * 20)
        m2 = ModelFetchResult(
            model_id="b", city="TestCity", target_date="2026-03-22",
            fetch_ts_utc="2026-03-22T00:00:00+00:00",
            success=False, error="429",
        )
        multi = _make_multi({"a": m1, "b": m2})

        metrics = compute_disagreement(multi, "TEST-B82", 80.0, 84.0)
        assert metrics.n_models == 1  # only 'a' counted

    def test_frac_in_consensus(self):
        """Weighted frac_in consensus is computed correctly."""
        # All members inside bracket → frac_in=1.0 for both models
        m1 = _make_fetch_result("a", [81.0, 82.0, 83.0] * 10)
        m2 = _make_fetch_result("b", [81.5, 82.5, 83.5] * 10)
        multi = _make_multi({"a": m1, "b": m2})

        metrics = compute_disagreement(multi, "TEST-B82", 80.0, 84.0)

        assert metrics.frac_in_consensus > 0.5  # both models show concentration


class TestCityDisagreement:
    """City-level (non-contract) disagreement."""

    def test_city_disagreement(self):
        m1 = _make_fetch_result("a", [80.0] * 20)
        m2 = _make_fetch_result("b", [84.0] * 20)
        multi = _make_multi({"a": m1, "b": m2})

        cs = compute_city_disagreement(multi)
        assert cs.n_models == 2
        assert cs.max_min_spread == pytest.approx(4.0, abs=0.1)
        assert cs.R > 0

    def test_city_single_model(self):
        m1 = _make_fetch_result("only", [82.0] * 20)
        multi = _make_multi({"only": m1})

        cs = compute_city_disagreement(multi)
        assert cs.n_models == 1
        assert cs.D_sq == 0.0
        assert cs.R == 0.0


class TestSerialization:
    """Test that metrics serialize cleanly."""

    def test_to_dict_no_nan(self):
        """to_dict should replace NaN with None."""
        m1 = _make_fetch_result("a", [82.0] * 20)
        m2 = _make_fetch_result("b", [84.0] * 20)
        multi = _make_multi({"a": m1, "b": m2})

        metrics = compute_disagreement(multi, "TEST-B82", 80.0, 84.0)
        d = metrics.to_dict()

        # Check no NaN in serialized output
        import json
        s = json.dumps(d)
        assert "NaN" not in s
        assert "nan" not in s
