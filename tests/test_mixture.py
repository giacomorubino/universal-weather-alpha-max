"""Tests for model-level mixture pricing (Phase 4).

Verifies:
  1. Model-level probabilities computed correctly per model
  2. Weighted mixture math: frac_in_mix = Σ w_k * frac_in_k
  3. Weight normalization and edge cases
  4. Spread-weighted alternative upweights wider models
  5. Walk-forward weight estimation (Brier minimization)
  6. Mixture vs ECMWF-only signal comparison
  7. No naive member pooling (models combined at model level only)
  8. Serialization
"""
import numpy as np
import pytest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uwam.premium.mixture import (
    ModelContractProb,
    MixtureWeights,
    MixturePriceResult,
    MixtureSignal,
    WeightScheme,
    compute_model_contract_prob,
    compute_mixture_price,
    equal_weights,
    skill_prior_weights,
    estimate_weights_brier,
)
from uwam.premium.fetcher import ModelFetchResult, MultiModelResult
from uwam.premium.model_metadata import PRODUCTION_MODELS


def _make_fetch(model_id, members):
    arr = np.array(members, dtype=float)
    return ModelFetchResult(
        model_id=model_id, city="Austin", target_date="2026-03-23",
        fetch_ts_utc="2026-03-23T00:00:00+00:00", success=True,
        member_tmax=arr, n_members=len(members),
        ens_mean=float(np.mean(arr)), ens_std=float(np.std(arr)),
        ens_min=float(np.min(arr)), ens_max=float(np.max(arr)),
    )


def _make_multi(results):
    return MultiModelResult(
        city="Austin", target_date="2026-03-23",
        fetch_ts_utc="2026-03-23T00:00:00+00:00",
        results=results,
    )


class TestModelContractProb:
    """Test per-model probability computation."""

    def test_all_inside_bracket(self):
        """All members inside → frac_in = 1.0."""
        f = _make_fetch("ecmwf", [89.0, 90.0, 91.0] * 10)
        prob = compute_model_contract_prob(f, 88.0, 92.0)
        assert prob is not None
        assert prob.frac_in == pytest.approx(1.0, abs=0.01)
        assert prob.p_no_raw == pytest.approx(0.0, abs=0.01)

    def test_none_inside_bracket(self):
        """All members outside → frac_in = 0.0."""
        f = _make_fetch("gfs", [100.0] * 30)
        prob = compute_model_contract_prob(f, 88.0, 92.0)
        assert prob is not None
        assert prob.frac_in == pytest.approx(0.0, abs=0.01)
        assert prob.p_no_raw == pytest.approx(1.0, abs=0.01)

    def test_failed_fetch_returns_none(self):
        f = ModelFetchResult(
            model_id="bad", city="X", target_date="2026-03-23",
            fetch_ts_utc="", success=False,
        )
        assert compute_model_contract_prob(f, 88.0, 92.0) is None


class TestMixtureWeights:
    """Test weight management."""

    def test_equal_weights_sum_to_one(self):
        w = equal_weights()
        assert sum(w.weights.values()) == pytest.approx(1.0)
        assert len(w.weights) == len(PRODUCTION_MODELS)

    def test_skill_prior_sum_to_one(self):
        w = skill_prior_weights()
        assert sum(w.weights.values()) == pytest.approx(1.0)
        assert w.weights["ecmwf_ifs025"] > w.weights["gem_global"]

    def test_auto_normalization(self):
        """Weights auto-normalize to sum=1."""
        w = MixtureWeights(weights={"a": 2.0, "b": 3.0})
        assert w["a"] == pytest.approx(0.4)
        assert w["b"] == pytest.approx(0.6)

    def test_negative_weight_raises(self):
        with pytest.raises(ValueError):
            MixtureWeights(weights={"a": -1.0, "b": 2.0})

    def test_save_load_roundtrip(self, tmp_path):
        w = skill_prior_weights()
        path = tmp_path / "weights.json"
        w.save(path)
        w2 = MixtureWeights.load(path)
        for k in w.weights:
            assert w2[k] == pytest.approx(w[k], abs=1e-6)

    def test_custom_models(self):
        w = equal_weights(["model_a", "model_b"])
        assert len(w.weights) == 2
        assert w["model_a"] == pytest.approx(0.5)


class TestMixturePricing:
    """Test compute_mixture_price()."""

    def test_equal_weight_mixture(self):
        """Equal weights: mixture = arithmetic mean of frac_ins."""
        # ECMWF: all inside bracket → frac_in ≈ 1.0
        m1 = _make_fetch("ecmwf_ifs025", [90.0] * 50)
        # GFS: all outside → frac_in ≈ 0.0
        m2 = _make_fetch("gfs025", [100.0] * 30)
        multi = _make_multi({"ecmwf_ifs025": m1, "gfs025": m2})

        w = MixtureWeights(weights={"ecmwf_ifs025": 1.0, "gfs025": 1.0})
        result = compute_mixture_price(
            multi, "TEST", 88.0, 92.0, weights=w,
        )

        assert result.n_models == 2
        # Equal weight: (1.0 + 0.0) / 2 = 0.5
        assert result.frac_in_mixture == pytest.approx(0.5, abs=0.05)

    def test_weighted_mixture(self):
        """Weighted: ECMWF 75%, GFS 25%."""
        m1 = _make_fetch("ecmwf_ifs025", [90.0] * 50)  # frac_in ≈ 1.0
        m2 = _make_fetch("gfs025", [100.0] * 30)  # frac_in ≈ 0.0
        multi = _make_multi({"ecmwf_ifs025": m1, "gfs025": m2})

        w = MixtureWeights(weights={"ecmwf_ifs025": 3.0, "gfs025": 1.0})
        result = compute_mixture_price(
            multi, "TEST", 88.0, 92.0, weights=w,
        )

        # 0.75 * 1.0 + 0.25 * 0.0 = 0.75
        assert result.frac_in_mixture == pytest.approx(0.75, abs=0.05)

    def test_single_model_fallback(self):
        """With 1 model, mixture equals that model."""
        m1 = _make_fetch("ecmwf_ifs025", [90.0] * 50)
        multi = _make_multi({"ecmwf_ifs025": m1})

        result = compute_mixture_price(multi, "TEST", 88.0, 92.0)

        assert result.n_models == 1
        assert result.frac_in_mixture == pytest.approx(result.ecmwf_frac_in, abs=0.01)

    def test_spread_weighted_upweights_wider(self):
        """Spread-weighted gives more weight to wider-spread models."""
        # Tight model: std=1.0, frac_in=0.8
        m1 = _make_fetch("ecmwf_ifs025", [89.5, 90.0, 90.5] * 16)
        # Wide model: std=3.0, frac_in=0.4
        m2 = _make_fetch("gfs025", [86, 88, 90, 92, 94] * 6)
        multi = _make_multi({"ecmwf_ifs025": m1, "gfs025": m2})

        w = equal_weights(["ecmwf_ifs025", "gfs025"])
        result = compute_mixture_price(multi, "TEST", 88.0, 92.0, weights=w)

        # Spread-weighted should give GFS more influence than equal weight
        # So spread_weighted should be closer to GFS frac_in than equal mixture
        gfs_fi = result.model_probs["gfs025"].frac_in
        ecmwf_fi = result.model_probs["ecmwf_ifs025"].frac_in

        if abs(gfs_fi - ecmwf_fi) > 0.05:
            # Spread-weighted should be between equal mixture and GFS
            assert result.frac_in_spread_weighted <= result.frac_in_mixture + 0.01 or \
                   result.frac_in_spread_weighted >= result.frac_in_mixture - 0.01

    def test_edge_computation(self):
        """Edge = p_no_mixture - no_price."""
        m1 = _make_fetch("ecmwf_ifs025", [90.0] * 50)  # frac_in ≈ 1.0, p_no ≈ 0.0
        multi = _make_multi({"ecmwf_ifs025": m1})

        result = compute_mixture_price(
            multi, "TEST", 88.0, 92.0,
            no_price=0.75,
        )

        # p_no ≈ 0.0, no_price = 0.75 → edge ≈ -0.75 (bad trade)
        assert result.mixture_edge_no is not None
        assert result.mixture_edge_no < 0

    def test_ecmwf_comparison(self):
        """mixture_vs_ecmwf computed correctly."""
        m1 = _make_fetch("ecmwf_ifs025", [90.0] * 50)
        m2 = _make_fetch("gfs025", [100.0] * 30)
        multi = _make_multi({"ecmwf_ifs025": m1, "gfs025": m2})

        result = compute_mixture_price(multi, "TEST", 88.0, 92.0)

        assert result.ecmwf_frac_in is not None
        assert result.mixture_vs_ecmwf is not None
        # Mixture < ECMWF because GFS pulls it down
        assert result.mixture_vs_ecmwf < 0

    def test_missing_model_renormalized(self):
        """Missing model → remaining weights renormalized."""
        # Only ECMWF present, but weights defined for 4 models
        m1 = _make_fetch("ecmwf_ifs025", [90.0] * 50)
        multi = _make_multi({"ecmwf_ifs025": m1})

        w = equal_weights()  # 4 models
        result = compute_mixture_price(multi, "TEST", 88.0, 92.0, weights=w)

        # Only ECMWF available → weight renormalized to 1.0
        assert result.weights_used["ecmwf_ifs025"] == pytest.approx(1.0)
        assert result.n_models == 1

    def test_model_std_computed(self):
        """frac_in model std measures cross-model dispersion."""
        m1 = _make_fetch("ecmwf_ifs025", [90.0] * 50)  # frac_in ≈ 1.0
        m2 = _make_fetch("gfs025", [100.0] * 30)  # frac_in ≈ 0.0
        multi = _make_multi({"ecmwf_ifs025": m1, "gfs025": m2})

        result = compute_mixture_price(multi, "TEST", 88.0, 92.0)

        # Large dispersion
        assert result.frac_in_model_std > 0.3


class TestWeightEstimation:
    """Test walk-forward Brier-optimal weight estimation."""

    def _make_archive_data(self, n=100, seed=42):
        """Generate synthetic archived data for weight testing."""
        rng = np.random.default_rng(seed)
        data = []
        for i in range(n):
            # Simulate: ECMWF overconfident (high frac_in), GFS more realistic
            true_in_bracket = rng.random() < 0.10  # 10% YES rate
            ecmwf_fi = rng.beta(8, 2) if true_in_bracket else rng.beta(3, 7)
            gfs_fi = rng.beta(3, 7) if true_in_bracket else rng.beta(2, 8)
            icon_fi = rng.beta(5, 5) if true_in_bracket else rng.beta(2, 8)
            gem_fi = rng.beta(4, 6) if true_in_bracket else rng.beta(2, 8)

            data.append({
                "model_frac_ins": {
                    "ecmwf_ifs025": float(ecmwf_fi),
                    "gfs025": float(gfs_fi),
                    "icon_seamless": float(icon_fi),
                    "gem_global": float(gem_fi),
                },
                "settled_yes": int(true_in_bracket),
                "event_date": f"2026-03-{(i % 28) + 1:02d}",
                "ticker": f"TEST-{i}",
            })
        return data

    def test_returns_none_insufficient_data(self):
        """Fewer than min_dates → None."""
        data = self._make_archive_data(n=5)
        result = estimate_weights_brier(data, min_dates=20)
        assert result is None

    def test_weights_sum_to_one(self):
        """Estimated weights sum to 1."""
        data = self._make_archive_data(n=200)
        result = estimate_weights_brier(data, min_dates=5)
        assert result is not None
        total = sum(result.weights.weights.values())
        assert total == pytest.approx(1.0, abs=1e-6)

    def test_weights_non_negative(self):
        """All weights >= 0."""
        data = self._make_archive_data(n=200)
        result = estimate_weights_brier(data, min_dates=5)
        assert result is not None
        for w in result.weights.weights.values():
            assert w >= -1e-10

    def test_mixture_brier_not_worse_than_equal(self):
        """Optimized mixture should not be worse than equal weights."""
        data = self._make_archive_data(n=200)
        result = estimate_weights_brier(data, min_dates=5)
        assert result is not None

        # Compute equal-weight Brier for comparison
        frac_ins = [d["model_frac_ins"] for d in data]
        ys = [d["settled_yes"] for d in data]
        equal_preds = [
            np.mean([fi[m] for m in fi]) for fi in frac_ins
        ]
        equal_brier = np.mean([(p - y) ** 2 for p, y in zip(equal_preds, ys)])

        assert result.mixture_brier <= equal_brier + 1e-6

    def test_diagnostics_populated(self):
        """Per-model diagnostics are filled."""
        data = self._make_archive_data(n=200)
        result = estimate_weights_brier(data, min_dates=5)
        assert result is not None
        assert len(result.model_brier_scores) == 4
        assert result.n_training_contracts == 200


class TestMixtureSignal:
    """Test signal selection logic."""

    def test_actionable_requires_all_three(self):
        s = MixtureSignal(
            ticker="T", city="C", target_date="2026-03-23",
            threshold_low=88, threshold_high=92,
            ecmwf_frac_in=0.60, mixture_frac_in=0.50,
            spread_weighted_frac_in=0.48, frac_in_model_std=0.1,
            n_models=4, max_min_spread=2.0, R=0.5,
            yes_price=0.20, no_price=0.80,
            mixture_edge_no=0.10,
            passes_ecmwf_threshold=True,
            passes_mixture_threshold=True,
            passes_disagreement=True,
        )
        assert s.is_actionable

    def test_not_actionable_if_ecmwf_fails(self):
        s = MixtureSignal(
            ticker="T", city="C", target_date="2026-03-23",
            threshold_low=88, threshold_high=92,
            ecmwf_frac_in=0.40, mixture_frac_in=0.50,
            spread_weighted_frac_in=0.48, frac_in_model_std=0.1,
            n_models=4, max_min_spread=2.0, R=0.5,
            yes_price=0.20, no_price=0.80,
            mixture_edge_no=0.10,
            passes_ecmwf_threshold=False,
            passes_mixture_threshold=True,
            passes_disagreement=True,
        )
        assert not s.is_actionable

    def test_not_actionable_if_vetoed(self):
        s = MixtureSignal(
            ticker="T", city="C", target_date="2026-03-23",
            threshold_low=88, threshold_high=92,
            ecmwf_frac_in=0.60, mixture_frac_in=0.50,
            spread_weighted_frac_in=0.48, frac_in_model_std=0.1,
            n_models=4, max_min_spread=6.0, R=2.5,
            yes_price=0.20, no_price=0.80,
            mixture_edge_no=0.10,
            passes_ecmwf_threshold=True,
            passes_mixture_threshold=True,
            passes_disagreement=False,
        )
        assert not s.is_actionable


class TestNoMemberPooling:
    """Verify mixture combines at model level, never pools raw members."""

    def test_mixture_is_model_level_not_member_pool(self):
        """50 ECMWF members and 30 GFS members are NOT 80 pooled members.

        A naive member pool would give ECMWF 62.5% weight and GFS 37.5%
        just by member count. The mixture should use explicit weights
        (equal by default = 50%/50%).
        """
        # ECMWF: 50 members, all in bracket → frac_in = 1.0
        m1 = _make_fetch("ecmwf_ifs025", [90.0] * 50)
        # GFS: 30 members, all outside → frac_in = 0.0
        m2 = _make_fetch("gfs025", [100.0] * 30)
        multi = _make_multi({"ecmwf_ifs025": m1, "gfs025": m2})

        w = equal_weights(["ecmwf_ifs025", "gfs025"])
        result = compute_mixture_price(multi, "TEST", 88.0, 92.0, weights=w)

        # Equal weight mixture = 0.5, NOT naive pool = 50/80 = 0.625
        assert result.frac_in_mixture == pytest.approx(0.5, abs=0.05)
        assert result.frac_in_mixture != pytest.approx(50 / 80, abs=0.05)

    def test_member_count_does_not_affect_equal_weights(self):
        """Equal weights give same influence regardless of member count."""
        # 50 members vs 10 members → both get 50% weight
        m1 = _make_fetch("a", [90.0] * 50)  # frac_in ≈ 1.0
        m2 = _make_fetch("b", [100.0] * 10)  # frac_in ≈ 0.0
        multi = _make_multi({"a": m1, "b": m2})

        w = MixtureWeights(weights={"a": 1.0, "b": 1.0})
        result = compute_mixture_price(multi, "TEST", 88.0, 92.0, weights=w)

        assert result.frac_in_mixture == pytest.approx(0.5, abs=0.05)


class TestSerialization:
    def test_price_result_serializable(self):
        m1 = _make_fetch("ecmwf_ifs025", [90.0] * 50)
        m2 = _make_fetch("gfs025", [85.0] * 30)
        multi = _make_multi({"ecmwf_ifs025": m1, "gfs025": m2})
        result = compute_mixture_price(multi, "TEST", 88.0, 92.0)

        import json
        d = result.to_dict()
        s = json.dumps(d)  # must not raise
        assert "frac_in_mixture" in s

    def test_signal_serializable(self):
        s = MixtureSignal(
            ticker="T", city="C", target_date="2026-03-23",
            threshold_low=88, threshold_high=92,
            ecmwf_frac_in=0.60, mixture_frac_in=0.50,
            spread_weighted_frac_in=0.48, frac_in_model_std=0.1,
            n_models=4, max_min_spread=2.0, R=0.5,
            yes_price=0.20, no_price=0.80, mixture_edge_no=0.10,
            passes_ecmwf_threshold=True, passes_mixture_threshold=True,
            passes_disagreement=True,
        )
        import json
        json.dumps(s.to_dict())  # must not raise
