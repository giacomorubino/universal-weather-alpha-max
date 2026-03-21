"""Calibration module — map frac_in to calibrated P(YES settles).

The ECMWF ensemble is systematically underdispersed for Kalshi's 2°F
temperature brackets. frac_in (fraction of ensemble members inside a
bracket) is an overconfidence indicator, NOT a calibrated probability.

This module provides:
  - DecreasingIsotonicCalibrator: monotone decreasing g(frac_in) → P(YES)
  - BucketConditionedCalibrator: per-price-regime isotonic maps
  - CalibrationResult: fitted artifact with walk-forward diagnostics

Key invariant: higher frac_in → LOWER P(YES settles), enforced via
isotonic regression with decreasing constraint.
"""
from uwam.calibration.calibrator import (
    DecreasingIsotonicCalibrator,
    BucketConditionedCalibrator,
    CalibrationResult,
    WalkForwardFold,
)

__all__ = [
    "DecreasingIsotonicCalibrator",
    "BucketConditionedCalibrator",
    "CalibrationResult",
    "WalkForwardFold",
]
