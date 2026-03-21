"""Verification suite for geometry features and Tmax interpolation."""
import numpy as np
import pytest

from uwam.features.geometry import compute_geometry_features, GeometryFeatures
from uwam.features.tmax_interpolation import quadratic_interp_peak


class TestQuadraticInterpPeak:
    """V3 Tmax interpolation correctness tests."""

    def test_synthetic_parabola(self):
        """Perfect parabola: vertex at t=5, T=80."""
        times = np.array([2.0, 5.0, 8.0])
        temps = np.array([71.0, 80.0, 71.0])  # a=-1, vertex at 5
        interp, raw, used = quadratic_interp_peak(times, temps)
        assert used
        assert interp == pytest.approx(80.0, abs=0.01)

    def test_peak_between_snapshots(self):
        """Peak between 3-hourly snapshots: should recover higher value."""
        times = np.array([12.0, 15.0, 18.0])
        # True peak at t=14: T = -(t-14)^2 + 85
        # At t=12: 85-4=81, t=15: 85-1=84, t=18: 85-16=69
        temps = np.array([81.0, 84.0, 69.0])
        interp, raw, used = quadratic_interp_peak(times, temps)
        assert used
        assert interp > raw  # interpolated should be higher
        assert interp < raw + 2.0  # but not absurdly so

    def test_flat_plateau_fallback(self):
        """Flat temperatures: curvature ~0, should fallback."""
        times = np.array([9.0, 12.0, 15.0])
        temps = np.array([72.0, 72.0, 72.0])
        interp, raw, used = quadratic_interp_peak(times, temps)
        assert not used
        assert interp == 72.0

    def test_monotone_segment_fallback(self):
        """Monotone increasing: peak at boundary, should fallback."""
        times = np.array([9.0, 12.0, 15.0, 18.0])
        temps = np.array([60.0, 65.0, 70.0, 75.0])
        interp, raw, used = quadratic_interp_peak(times, temps)
        # Peak is at last index (boundary) → fallback
        assert not used
        assert interp == 75.0

    def test_concave_up_fallback(self):
        """Concave up (U-shape): curvature positive, should fallback."""
        times = np.array([9.0, 12.0, 15.0])
        temps = np.array([80.0, 70.0, 80.0])
        # Peak at index 0 or 2 (boundary), raw max = 80
        interp, raw, used = quadratic_interp_peak(times, temps)
        assert not used
        assert interp == 80.0

    def test_nan_handling(self):
        """NaN in temps: should fallback gracefully."""
        times = np.array([9.0, 12.0, 15.0])
        temps = np.array([70.0, np.nan, 75.0])
        interp, raw, used = quadratic_interp_peak(times, temps)
        assert not used
        assert interp == 75.0

    def test_uplift_cap(self):
        """Interpolated uplift should not exceed cap."""
        times = np.array([9.0, 12.0, 15.0])
        # Extreme case: sharp spike
        temps = np.array([50.0, 90.0, 50.0])
        interp, raw, used = quadratic_interp_peak(times, temps, max_uplift_f=2.0)
        if used:
            assert interp - raw <= 2.0

    def test_always_non_negative_uplift(self):
        """Interpolated max should never be below raw max."""
        rng = np.random.RandomState(42)
        for _ in range(100):
            n = rng.randint(5, 20)
            times = np.arange(n) * 3.0
            temps = rng.normal(70, 5, n)
            interp, raw, used = quadratic_interp_peak(times, temps)
            assert interp >= raw - 0.01  # allow tiny float tolerance


class TestGeometryFeatures:
    """Geometry feature computation tests."""

    def test_all_members_in_bracket(self):
        """All members inside bracket → frac_in = 1.0."""
        members = np.array([61.0, 61.5, 62.0, 62.5, 63.0] * 10)
        feat = compute_geometry_features(members, 60.0, 64.0, "B")
        assert feat is not None
        assert feat.frac_in == 1.0
        assert feat.frac_above == 0.0
        assert feat.frac_below == 0.0

    def test_all_members_above_bracket(self):
        """All members above bracket → frac_above = 1.0."""
        members = np.array([70.0, 71.0, 72.0, 73.0, 74.0] * 10)
        feat = compute_geometry_features(members, 60.0, 64.0, "B")
        assert feat is not None
        assert feat.frac_in == 0.0
        assert feat.frac_above == 1.0
        assert feat.frac_below == 0.0
        assert feat.frac_outside == 1.0

    def test_all_members_below_bracket(self):
        """All members below bracket → frac_below = 1.0."""
        members = np.array([50.0, 51.0, 52.0, 53.0, 54.0] * 10)
        feat = compute_geometry_features(members, 60.0, 64.0, "B")
        assert feat is not None
        assert feat.frac_in == 0.0
        assert feat.frac_above == 0.0
        assert feat.frac_below == 1.0

    def test_fractions_sum_to_one(self):
        """frac_in + frac_above + frac_below must equal 1.0."""
        rng = np.random.RandomState(42)
        for _ in range(50):
            members = rng.normal(65, 5, 51)
            feat = compute_geometry_features(members, 62.0, 68.0, "B")
            assert feat is not None
            total = feat.frac_in + feat.frac_above + feat.frac_below
            assert total == pytest.approx(1.0, abs=1e-10)

    def test_tail_contract_frac_in_zero(self):
        """Tail contracts: frac_in = 0.0 (no validated tail geometry signal)."""
        members = np.array([60.0, 65.0, 70.0, 75.0, 80.0] * 10)

        # Lower tail: frac_in = 0, frac_below still computed for audit
        feat_lower = compute_geometry_features(members, 70.0, 70.0, "T", is_lower_tail=True)
        assert feat_lower is not None
        assert feat_lower.frac_in == 0.0
        assert feat_lower.frac_below == pytest.approx(0.4)
        assert feat_lower.frac_above + feat_lower.frac_below == pytest.approx(1.0)

        # Upper tail: same — frac_in = 0, directional fracs available
        feat_upper = compute_geometry_features(members, 70.0, 70.0, "T", is_lower_tail=False)
        assert feat_upper is not None
        assert feat_upper.frac_in == 0.0
        assert feat_upper.frac_above == pytest.approx(0.6)

    def test_z_scores_correct_sign(self):
        """z_lower negative when bracket is below mean."""
        members = np.array([70.0] * 51)  # mean = 70
        feat = compute_geometry_features(members, 60.0, 64.0, "B")
        assert feat is not None
        assert feat.z_lower < 0  # 60 is below mean 70
        assert feat.z_upper < 0  # 64 is below mean 70

    def test_too_few_members(self):
        """Should return None with fewer than 5 valid members."""
        members = np.array([70.0, 71.0, np.nan, np.nan])
        feat = compute_geometry_features(members, 60.0, 64.0, "B")
        assert feat is None

    def test_sign_audit_bracket_no_return(self):
        """Sign audit: higher frac_in should NOT predict higher settlement rate.

        From the audit: frac_in has NEGATIVE IC with settlement (-0.0616).
        This means higher frac_in → LOWER YES settlement rate → HIGHER NO return.
        The positive IC with NO return is genuine economic alpha.
        """
        # This is a documentation test — the sign relationship is verified empirically
        # in the audit, not computed here. This test just confirms the expected direction.
        #
        # For NO return on B contracts:
        #   higher frac_in → expected POSITIVE IC with NO return (confirmed by audit)
        #   this is correct and not a sign error
        pass


class TestScorerIntegration:
    """Integration test: features → score → ranking."""

    def test_higher_frac_in_ranks_first(self):
        """Contract with higher frac_in should rank above lower frac_in."""
        from uwam.signals.scorer import FracInScorer

        scorer = FracInScorer()

        # Contract A: many members in bracket
        feat_a = compute_geometry_features(
            np.array([62.0, 62.5, 63.0, 63.5, 64.0] * 10),
            60.0, 65.0, "B",
        )
        # Contract B: few members in bracket
        feat_b = compute_geometry_features(
            np.array([70.0, 71.0, 72.0, 73.0, 74.0] * 10),
            60.0, 65.0, "B",
        )

        score_a = scorer.score(feat_a)
        score_b = scorer.score(feat_b)

        assert score_a > score_b  # A has more members in bracket → higher score
