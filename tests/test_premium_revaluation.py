"""Tests for premium revaluation and enhanced policy.

Verifies:
  1. Premium revaluation integrates multi-model data correctly
  2. Position assessment classification is correct
  3. Enhanced policy adds disagreement rules without overriding base
  4. Most-conservative-wins logic
  5. Edge cases (no models, 1 model, missing data)
"""
import numpy as np
import pytest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uwam.premium.revaluation import (
    PremiumRevaluation,
    premium_revalue_position,
    _assess_position,
)
from uwam.premium.enhanced_policy import (
    evaluate_disagreement_policy,
    EnhancedDecision,
    DisagreementPolicyConfig,
    _more_severe,
)
from uwam.premium.fetcher import ModelFetchResult, MultiModelResult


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


class TestPremiumRevaluation:
    """Test premium_revalue_position()."""

    def test_strong_agreement(self):
        """Models agree → STRONG assessment."""
        m1 = _make_fetch("ecmwf_ifs025", [88, 89, 90, 91, 92] * 10)
        m2 = _make_fetch("gfs025", [87.5, 88.5, 89.5, 90.5, 91.5] * 6)
        multi = _make_multi({"ecmwf_ifs025": m1, "gfs025": m2})

        reval = premium_revalue_position(
            ticker="KXHIGHAUS-26MAR23-B90.5",
            city="Austin",
            target_date="2026-03-23",
            threshold_low=88.0,
            threshold_high=92.0,
            market_type="B",
            entry_frac_in=0.70,
            multi_result=multi,
        )

        assert reval.has_ecmwf
        assert reval.ecmwf_frac_in is not None
        assert reval.n_models == 2
        assert reval.R is not None
        assert reval.assessment in ("STRONG", "OK")

    def test_high_disagreement(self):
        """Models disagree significantly → EXIT_RECOMMENDED."""
        m1 = _make_fetch("ecmwf_ifs025", [90.0] * 50)
        m2 = _make_fetch("gfs025", [82.0] * 30)  # 8°F cooler
        multi = _make_multi({"ecmwf_ifs025": m1, "gfs025": m2})

        reval = premium_revalue_position(
            ticker="KXHIGHAUS-26MAR23-B90.5",
            city="Austin",
            target_date="2026-03-23",
            threshold_low=88.0,
            threshold_high=92.0,
            market_type="B",
            entry_frac_in=0.70,
            multi_result=multi,
        )

        assert reval.max_min_spread > 7.0
        assert reval.veto_recommended
        assert reval.assessment == "EXIT_RECOMMENDED"

    def test_no_multi_model(self):
        """No multi-model data → uses ECMWF only."""
        ecmwf = np.array([88, 89, 90, 91, 92] * 10, dtype=float)

        reval = premium_revalue_position(
            ticker="KXHIGHAUS-26MAR23-B90.5",
            city="Austin",
            target_date="2026-03-23",
            threshold_low=88.0,
            threshold_high=92.0,
            market_type="B",
            entry_frac_in=0.70,
            multi_result=None,
            ecmwf_members=ecmwf,
        )

        assert reval.has_ecmwf
        assert reval.n_models == 0
        assert reval.R is None  # can't compute R without multi-model
        assert reval.assessment != "EXIT_RECOMMENDED"

    def test_frac_in_change_computed(self):
        """frac_in change from entry is computed."""
        m1 = _make_fetch("ecmwf_ifs025", [88, 89, 90, 91, 92] * 10)
        multi = _make_multi({"ecmwf_ifs025": m1})

        reval = premium_revalue_position(
            ticker="TEST",
            city="Austin",
            target_date="2026-03-23",
            threshold_low=88.0,
            threshold_high=92.0,
            market_type="B",
            entry_frac_in=0.70,
            multi_result=multi,
        )

        assert reval.frac_in_change is not None
        assert reval.frac_in_change == pytest.approx(
            reval.ecmwf_frac_in - 0.70, abs=0.01
        )

    def test_ecmwf_deteriorated(self):
        """ECMWF frac_in drops below minimum → DETERIORATED."""
        # All members far from bracket
        m1 = _make_fetch("ecmwf_ifs025", [100.0] * 50)
        m2 = _make_fetch("gfs025", [100.0] * 30)
        multi = _make_multi({"ecmwf_ifs025": m1, "gfs025": m2})

        reval = premium_revalue_position(
            ticker="TEST",
            city="Austin",
            target_date="2026-03-23",
            threshold_low=88.0,
            threshold_high=92.0,
            market_type="B",
            entry_frac_in=0.70,
            multi_result=multi,
        )

        assert reval.ecmwf_frac_in is not None
        assert reval.ecmwf_frac_in < 0.30
        assert reval.assessment == "DETERIORATED"


class TestEnhancedPolicy:
    """Test evaluate_disagreement_policy()."""

    def test_no_disagreement_preserves_base(self):
        """When models agree, base decision is preserved."""
        reval = PremiumRevaluation(
            n_models=2, R=0.3, max_min_spread=1.0,
            frac_in_std=0.05, consensus_change=-0.02,
            ecmwf_frac_in=0.65,
        )
        decision = evaluate_disagreement_policy(reval, base_action="hold")
        assert decision.final_action == "hold"
        assert not decision.disagreement_triggered

    def test_high_R_triggers_exit(self):
        """R above exit threshold overrides base hold."""
        reval = PremiumRevaluation(
            n_models=3, R=3.0, max_min_spread=2.0,
            frac_in_std=0.1,
        )
        decision = evaluate_disagreement_policy(reval, base_action="hold")
        assert decision.disagreement_triggered
        assert decision.final_action == "exit"

    def test_moderate_R_triggers_reduce(self):
        """R above reduce threshold but below exit."""
        reval = PremiumRevaluation(
            n_models=3, R=1.8, max_min_spread=2.0,
            frac_in_std=0.1,
        )
        decision = evaluate_disagreement_policy(reval, base_action="hold")
        assert decision.disagreement_triggered
        assert decision.final_action == "reduce"

    def test_disagreement_never_weakens_base_exit(self):
        """Disagreement HOLD does not override base EXIT."""
        reval = PremiumRevaluation(
            n_models=2, R=0.2, max_min_spread=0.5,
            frac_in_std=0.02,
        )
        decision = evaluate_disagreement_policy(reval, base_action="exit")
        assert decision.final_action == "exit"
        assert not decision.disagreement_triggered

    def test_mean_spread_exit(self):
        """Large mean spread triggers exit."""
        reval = PremiumRevaluation(
            n_models=3, R=0.5, max_min_spread=7.0,
            frac_in_std=0.1,
        )
        config = DisagreementPolicyConfig(mean_spread_exit=6.0)
        decision = evaluate_disagreement_policy(reval, base_action="hold", config=config)
        assert decision.disagreement_triggered
        assert decision.final_action == "exit"

    def test_ecmwf_weak_with_disagreement(self):
        """ECMWF below threshold AND R > 1.0 → exit."""
        reval = PremiumRevaluation(
            n_models=3, R=1.2, max_min_spread=3.0,
            frac_in_std=0.1, ecmwf_frac_in=0.45,
        )
        decision = evaluate_disagreement_policy(reval, base_action="hold")
        assert decision.disagreement_triggered
        assert "ecmwf_weak" in str(decision.disagreement_reasons)

    def test_consensus_drop_reduce(self):
        """Consensus frac_in dropped from entry → reduce."""
        reval = PremiumRevaluation(
            n_models=3, R=0.5, max_min_spread=1.5,
            frac_in_std=0.08, consensus_change=-0.12,
        )
        decision = evaluate_disagreement_policy(reval, base_action="hold")
        assert decision.disagreement_triggered
        assert decision.final_action == "reduce"

    def test_insufficient_models_no_action(self):
        """With < 2 models, no disagreement action."""
        reval = PremiumRevaluation(n_models=1, R=None)
        decision = evaluate_disagreement_policy(reval, base_action="hold")
        assert not decision.disagreement_triggered
        assert decision.final_action == "hold"


class TestMoreSevere:
    """Test action severity ordering."""

    def test_exit_beats_hold(self):
        assert _more_severe("exit", "hold") == "exit"

    def test_exit_beats_reduce(self):
        assert _more_severe("exit", "reduce") == "exit"

    def test_reduce_beats_hold(self):
        assert _more_severe("reduce", "hold") == "reduce"

    def test_same_action(self):
        assert _more_severe("hold", "hold") == "hold"


class TestSerialization:
    """Test serialization of premium revaluation."""

    def test_premium_reval_to_dict(self):
        reval = PremiumRevaluation(
            ticker="TEST", city="Austin", n_models=2,
            R=1.5, ecmwf_frac_in=0.65, assessment="OK",
        )
        d = reval.to_dict()
        import json
        s = json.dumps(d)  # must not raise
        assert "TEST" in s
        assert "1.5" in s

    def test_enhanced_decision_to_dict(self):
        decision = EnhancedDecision(
            base_action="hold", disagreement_action="reduce",
            final_action="reduce", assessment="WEAKENED",
        )
        d = decision.to_dict()
        import json
        s = json.dumps(d)
        assert "reduce" in s
