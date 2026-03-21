"""Decreasing isotonic calibration: frac_in → P(YES settles).

Two calibrators:
  1. DecreasingIsotonicCalibrator — global monotone decreasing map
  2. BucketConditionedCalibrator — separate maps per YES price regime,
     falling back to global when per-bucket data is insufficient

Both enforce the key invariant: higher frac_in → lower P(YES settles).

Walk-forward protocol:
  At each fold boundary, fit on all prior data and evaluate on the holdout
  period. This prevents any look-ahead bias in calibration quality metrics.

Bootstrap confidence intervals:
  95% CI on the fitted curve via resampling with replacement (n=1000).
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Minimum samples per isotonic fit to avoid overfitting
MIN_SAMPLES_GLOBAL = 30
MIN_SAMPLES_BUCKET = 200

# Walk-forward defaults
DEFAULT_N_FOLDS = 5
DEFAULT_BOOTSTRAP_ITERS = 1000

# YES price bucket boundaries (in dollars)
PRICE_BUCKETS = {
    "<15c": (0.0, 0.15),
    "15-30c": (0.15, 0.30),
    "30-50c": (0.30, 0.50),
    "50c+": (0.50, 1.01),
}

# Maximum acceptable walk-forward OOS calibration error (percentage points)
MAX_OOS_CAL_ERROR_PP = 5.0


@dataclass
class WalkForwardFold:
    """Result from one walk-forward fold."""
    fold_idx: int
    train_start: date | None
    train_end: date
    test_start: date
    test_end: date
    n_train: int
    n_test: int
    train_cal_error_pp: float   # mean absolute calibration error on train
    test_cal_error_pp: float    # mean absolute calibration error on test
    test_mean_predicted: float
    test_mean_actual: float


@dataclass
class CalibrationResult:
    """Complete calibration artifact with diagnostics."""
    calibrator_type: str        # "global_isotonic" or "bucket_conditioned"
    fitted_at: str              # ISO timestamp
    n_training_samples: int
    global_yes_rate: float      # unconditional P(YES) in training data

    # Walk-forward diagnostics
    folds: list[WalkForwardFold] = field(default_factory=list)
    mean_oos_cal_error_pp: float = 0.0

    # Bootstrap 95% CI (only for global calibrator)
    bootstrap_ci_lower: list[float] = field(default_factory=list)
    bootstrap_ci_upper: list[float] = field(default_factory=list)
    bootstrap_grid: list[float] = field(default_factory=list)

    # Bucket diagnostics (for bucket-conditioned)
    bucket_stats: dict[str, dict] = field(default_factory=dict)
    buckets_using_global_fallback: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "calibrator_type": self.calibrator_type,
            "fitted_at": self.fitted_at,
            "n_training_samples": self.n_training_samples,
            "global_yes_rate": round(self.global_yes_rate, 6),
            "mean_oos_cal_error_pp": round(self.mean_oos_cal_error_pp, 2),
            "n_folds": len(self.folds),
            "folds": [
                {
                    "fold_idx": f.fold_idx,
                    "train_end": str(f.train_end),
                    "test_start": str(f.test_start),
                    "test_end": str(f.test_end),
                    "n_train": f.n_train,
                    "n_test": f.n_test,
                    "train_cal_error_pp": round(f.train_cal_error_pp, 2),
                    "test_cal_error_pp": round(f.test_cal_error_pp, 2),
                }
                for f in self.folds
            ],
            "bucket_stats": self.bucket_stats,
            "buckets_using_global_fallback": self.buckets_using_global_fallback,
        }
        return d

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)


def _fit_decreasing_isotonic(
    x: np.ndarray, y: np.ndarray
) -> Any:
    """Fit a monotone DECREASING isotonic regression.

    sklearn's IsotonicRegression only supports increasing by default.
    For decreasing: negate y, fit increasing, negate predictions.
    """
    from sklearn.isotonic import IsotonicRegression

    iso = IsotonicRegression(increasing=True, out_of_bounds="clip")
    iso.fit(x, -y.astype(float))
    return iso


def _predict_decreasing(iso: Any, x: np.ndarray) -> np.ndarray:
    """Predict from a negated isotonic model, clipping to [0, 1]."""
    raw = -iso.predict(x)
    return np.clip(raw, 0.0, 1.0)


def _calibration_error_pp(
    predicted: np.ndarray, actual: np.ndarray, n_bins: int = 10
) -> float:
    """Mean absolute calibration error in percentage points.

    Bins predictions into n_bins quantile bins and compares mean predicted
    vs mean actual per bin. Returns the mean absolute difference in pp.
    """
    if len(predicted) < n_bins:
        # Too few samples for binning; use raw difference
        return float(abs(np.mean(predicted) - np.mean(actual))) * 100

    # Quantile-based binning
    bin_edges = np.percentile(predicted, np.linspace(0, 100, n_bins + 1))
    bin_edges[-1] += 1e-6  # include max value

    errors = []
    for i in range(n_bins):
        mask = (predicted >= bin_edges[i]) & (predicted < bin_edges[i + 1])
        if np.sum(mask) >= 5:
            pred_mean = np.mean(predicted[mask])
            act_mean = np.mean(actual[mask])
            errors.append(abs(pred_mean - act_mean) * 100)

    return float(np.mean(errors)) if errors else 0.0


class DecreasingIsotonicCalibrator:
    """Global monotone decreasing isotonic regression: frac_in → P(YES).

    Enforces: higher frac_in → lower P(YES settles).
    Walk-forward validated with bootstrap confidence intervals.
    """

    def __init__(self):
        self._iso = None
        self._global_rate: float = 0.0
        self._fitted: bool = False
        self.result: CalibrationResult | None = None

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    def fit(
        self,
        frac_in: np.ndarray,
        settled_yes: np.ndarray,
        dates: np.ndarray | None = None,
        n_folds: int = DEFAULT_N_FOLDS,
        n_bootstrap: int = DEFAULT_BOOTSTRAP_ITERS,
    ) -> CalibrationResult:
        """Fit the decreasing isotonic calibrator.

        Args:
            frac_in: array of frac_in values, shape (N,)
            settled_yes: array of 0/1 settlement outcomes, shape (N,)
            dates: array of event dates (for walk-forward splits)
            n_folds: number of walk-forward folds
            n_bootstrap: bootstrap iterations for confidence intervals

        Returns:
            CalibrationResult with diagnostics.
        """
        frac_in = np.asarray(frac_in, dtype=float)
        settled_yes = np.asarray(settled_yes, dtype=float)

        n = len(frac_in)
        if n < MIN_SAMPLES_GLOBAL:
            raise ValueError(
                f"Need >= {MIN_SAMPLES_GLOBAL} samples, got {n}"
            )

        self._global_rate = float(np.mean(settled_yes))

        # Fit on full training data
        self._iso = _fit_decreasing_isotonic(frac_in, settled_yes)
        self._fitted = True

        # Walk-forward validation
        folds: list[WalkForwardFold] = []
        if dates is not None:
            dates = np.asarray(dates)
            unique_dates = np.sort(np.unique(dates))
            n_dates = len(unique_dates)
            fold_size = max(1, n_dates // n_folds)

            for fold_idx in range(n_folds):
                # Expanding window: train on all data before fold
                test_start_idx = (fold_idx + 1) * fold_size
                if fold_idx == 0:
                    # Skip first fold (no training data)
                    continue
                if test_start_idx >= n_dates:
                    break

                test_end_idx = min((fold_idx + 2) * fold_size, n_dates) - 1
                split_date = unique_dates[test_start_idx - 1]
                test_start_date = unique_dates[test_start_idx]
                test_end_date = unique_dates[test_end_idx]

                train_mask = dates <= split_date
                test_mask = (dates > split_date) & (dates <= test_end_date)

                n_train = int(np.sum(train_mask))
                n_test = int(np.sum(test_mask))

                if n_train < MIN_SAMPLES_GLOBAL or n_test < 10:
                    continue

                # Fit on train, predict on test
                fold_iso = _fit_decreasing_isotonic(
                    frac_in[train_mask], settled_yes[train_mask]
                )
                train_pred = _predict_decreasing(fold_iso, frac_in[train_mask])
                test_pred = _predict_decreasing(fold_iso, frac_in[test_mask])

                folds.append(WalkForwardFold(
                    fold_idx=fold_idx,
                    train_start=None,
                    train_end=split_date,
                    test_start=test_start_date,
                    test_end=test_end_date,
                    n_train=n_train,
                    n_test=n_test,
                    train_cal_error_pp=_calibration_error_pp(
                        train_pred, settled_yes[train_mask]
                    ),
                    test_cal_error_pp=_calibration_error_pp(
                        test_pred, settled_yes[test_mask]
                    ),
                    test_mean_predicted=float(np.mean(test_pred)),
                    test_mean_actual=float(np.mean(settled_yes[test_mask])),
                ))

        mean_oos = float(np.mean([f.test_cal_error_pp for f in folds])) if folds else 0.0

        # Bootstrap confidence intervals
        grid = np.linspace(0.0, 1.0, 101)
        ci_lower = np.zeros(len(grid))
        ci_upper = np.zeros(len(grid))

        if n_bootstrap > 0 and n >= MIN_SAMPLES_GLOBAL:
            rng = np.random.default_rng(42)
            boot_preds = np.zeros((n_bootstrap, len(grid)))
            for b in range(n_bootstrap):
                idx = rng.integers(0, n, size=n)
                boot_iso = _fit_decreasing_isotonic(
                    frac_in[idx], settled_yes[idx]
                )
                boot_preds[b] = _predict_decreasing(boot_iso, grid)

            ci_lower = np.percentile(boot_preds, 2.5, axis=0)
            ci_upper = np.percentile(boot_preds, 97.5, axis=0)

        self.result = CalibrationResult(
            calibrator_type="global_isotonic",
            fitted_at=datetime.now(tz=None).isoformat(),
            n_training_samples=n,
            global_yes_rate=self._global_rate,
            folds=folds,
            mean_oos_cal_error_pp=mean_oos,
            bootstrap_ci_lower=ci_lower.tolist(),
            bootstrap_ci_upper=ci_upper.tolist(),
            bootstrap_grid=grid.tolist(),
        )

        logger.info(
            "Fitted global isotonic: n=%d, global_yes_rate=%.3f, "
            "mean_oos_cal_error=%.1fpp",
            n, self._global_rate, mean_oos,
        )

        return self.result

    def predict(self, frac_in: float | np.ndarray) -> np.ndarray:
        """Predict P(YES settles) given frac_in.

        Args:
            frac_in: scalar or array of frac_in values.

        Returns:
            Array of calibrated P(YES) values (monotone decreasing in frac_in).
        """
        if not self._fitted:
            raise RuntimeError("Calibrator not fitted. Call fit() first.")

        x = np.atleast_1d(np.asarray(frac_in, dtype=float))
        return _predict_decreasing(self._iso, x)

    def predict_scalar(self, frac_in: float) -> float:
        """Predict single P(YES settles) value."""
        return float(self.predict(frac_in)[0])

    def save(self, path: Path) -> None:
        """Save fitted calibrator to disk (isotonic model + diagnostics)."""
        import pickle

        path.mkdir(parents=True, exist_ok=True)
        state = {
            "iso": self._iso,
            "global_rate": self._global_rate,
            "fitted": self._fitted,
        }
        with open(path / "calibrator.pkl", "wb") as f:
            pickle.dump(state, f)
        if self.result:
            self.result.save(path / "calibration_result.json")
        logger.info("Saved calibrator to %s", path)

    @classmethod
    def load(cls, path: Path) -> "DecreasingIsotonicCalibrator":
        """Load fitted calibrator from disk."""
        import pickle

        cal = cls()
        with open(path / "calibrator.pkl", "rb") as f:
            state = pickle.load(f)
        cal._iso = state["iso"]
        cal._global_rate = state["global_rate"]
        cal._fitted = state["fitted"]

        result_path = path / "calibration_result.json"
        if result_path.exists():
            with open(result_path) as f:
                data = json.load(f)
            cal.result = CalibrationResult(
                calibrator_type=data["calibrator_type"],
                fitted_at=data["fitted_at"],
                n_training_samples=data["n_training_samples"],
                global_yes_rate=data["global_yes_rate"],
                mean_oos_cal_error_pp=data.get("mean_oos_cal_error_pp", 0.0),
            )

        logger.info("Loaded calibrator from %s (n=%d)", path, cal.result.n_training_samples if cal.result else 0)
        return cal


class BucketConditionedCalibrator:
    """Per-price-bucket decreasing isotonic calibration.

    Fits separate isotonic maps for each YES price regime:
      - <15c, 15-30c, 30-50c, 50c+

    Falls back to the global calibrator for any bucket with:
      - < 200 samples, OR
      - walk-forward OOS calibration error > 5pp
    """

    def __init__(self):
        self._global_cal = DecreasingIsotonicCalibrator()
        self._bucket_cals: dict[str, DecreasingIsotonicCalibrator] = {}
        self._bucket_fallback: set[str] = set()
        self._fitted: bool = False
        self.result: CalibrationResult | None = None

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    def fit(
        self,
        frac_in: np.ndarray,
        settled_yes: np.ndarray,
        yes_price: np.ndarray,
        dates: np.ndarray | None = None,
        n_folds: int = DEFAULT_N_FOLDS,
        n_bootstrap: int = DEFAULT_BOOTSTRAP_ITERS,
    ) -> CalibrationResult:
        """Fit global + per-bucket calibrators.

        Args:
            frac_in: array of frac_in values
            settled_yes: array of 0/1 outcomes
            yes_price: array of YES prices (0-1 dollars)
            dates: event dates for walk-forward
            n_folds: walk-forward folds
            n_bootstrap: bootstrap iterations for global CI
        """
        frac_in = np.asarray(frac_in, dtype=float)
        settled_yes = np.asarray(settled_yes, dtype=float)
        yes_price = np.asarray(yes_price, dtype=float)

        # Fit global first
        global_result = self._global_cal.fit(
            frac_in, settled_yes, dates,
            n_folds=n_folds, n_bootstrap=n_bootstrap,
        )

        # Fit per-bucket
        bucket_stats: dict[str, dict] = {}
        fallback_buckets: list[str] = []

        for bucket_name, (lo, hi) in PRICE_BUCKETS.items():
            mask = (yes_price >= lo) & (yes_price < hi)
            n_bucket = int(np.sum(mask))

            bucket_stats[bucket_name] = {
                "n_samples": n_bucket,
                "min_required": MIN_SAMPLES_BUCKET,
                "uses_global_fallback": False,
                "reason": "",
            }

            if n_bucket < MIN_SAMPLES_BUCKET:
                bucket_stats[bucket_name]["uses_global_fallback"] = True
                bucket_stats[bucket_name]["reason"] = (
                    f"insufficient samples ({n_bucket} < {MIN_SAMPLES_BUCKET})"
                )
                self._bucket_fallback.add(bucket_name)
                fallback_buckets.append(bucket_name)
                logger.info(
                    "Bucket %s: %d samples < %d, using global fallback",
                    bucket_name, n_bucket, MIN_SAMPLES_BUCKET,
                )
                continue

            # Fit bucket-specific calibrator
            bucket_cal = DecreasingIsotonicCalibrator()
            bucket_dates = dates[mask] if dates is not None else None
            bucket_result = bucket_cal.fit(
                frac_in[mask], settled_yes[mask], bucket_dates,
                n_folds=min(n_folds, 3),  # fewer folds for smaller buckets
                n_bootstrap=0,  # skip bootstrap for buckets
            )

            # Check OOS calibration error
            if bucket_result.mean_oos_cal_error_pp > MAX_OOS_CAL_ERROR_PP:
                bucket_stats[bucket_name]["uses_global_fallback"] = True
                bucket_stats[bucket_name]["reason"] = (
                    f"OOS cal error {bucket_result.mean_oos_cal_error_pp:.1f}pp "
                    f"> {MAX_OOS_CAL_ERROR_PP}pp"
                )
                self._bucket_fallback.add(bucket_name)
                fallback_buckets.append(bucket_name)
                logger.info(
                    "Bucket %s: OOS error %.1fpp > %.1fpp, using global fallback",
                    bucket_name, bucket_result.mean_oos_cal_error_pp,
                    MAX_OOS_CAL_ERROR_PP,
                )
            else:
                self._bucket_cals[bucket_name] = bucket_cal
                bucket_stats[bucket_name]["oos_cal_error_pp"] = round(
                    bucket_result.mean_oos_cal_error_pp, 2
                )
                bucket_stats[bucket_name]["yes_rate"] = round(
                    float(np.mean(settled_yes[mask])), 4
                )
                logger.info(
                    "Bucket %s: fitted (%d samples, OOS error %.1fpp)",
                    bucket_name, n_bucket, bucket_result.mean_oos_cal_error_pp,
                )

        self._fitted = True

        self.result = CalibrationResult(
            calibrator_type="bucket_conditioned",
            fitted_at=datetime.now(tz=None).isoformat(),
            n_training_samples=len(frac_in),
            global_yes_rate=float(np.mean(settled_yes)),
            folds=global_result.folds,
            mean_oos_cal_error_pp=global_result.mean_oos_cal_error_pp,
            bootstrap_ci_lower=global_result.bootstrap_ci_lower,
            bootstrap_ci_upper=global_result.bootstrap_ci_upper,
            bootstrap_grid=global_result.bootstrap_grid,
            bucket_stats=bucket_stats,
            buckets_using_global_fallback=fallback_buckets,
        )

        return self.result

    def _get_bucket(self, yes_price: float) -> str:
        """Return bucket name for a YES price."""
        for name, (lo, hi) in PRICE_BUCKETS.items():
            if lo <= yes_price < hi:
                return name
        return "50c+"

    def predict(
        self,
        frac_in: float | np.ndarray,
        yes_price: float | np.ndarray | None = None,
    ) -> np.ndarray:
        """Predict P(YES settles) using bucket-specific or global calibrator.

        Args:
            frac_in: scalar or array of frac_in values
            yes_price: scalar or array of YES prices (for bucket selection).
                       If None, uses global calibrator.
        """
        if not self._fitted:
            raise RuntimeError("Calibrator not fitted. Call fit() first.")

        x = np.atleast_1d(np.asarray(frac_in, dtype=float))

        if yes_price is None:
            return self._global_cal.predict(x)

        prices = np.atleast_1d(np.asarray(yes_price, dtype=float))
        result = np.zeros(len(x))

        for i in range(len(x)):
            bucket = self._get_bucket(float(prices[i]))
            if bucket in self._bucket_cals:
                result[i] = self._bucket_cals[bucket].predict_scalar(float(x[i]))
            else:
                result[i] = self._global_cal.predict_scalar(float(x[i]))

        return result

    def predict_scalar(self, frac_in: float, yes_price: float | None = None) -> float:
        """Predict single P(YES settles) value."""
        if yes_price is None:
            return self._global_cal.predict_scalar(frac_in)
        return float(self.predict(frac_in, yes_price)[0])

    def save(self, path: Path) -> None:
        """Save all calibrators to disk."""
        import pickle

        path.mkdir(parents=True, exist_ok=True)
        self._global_cal.save(path / "global")
        for name, cal in self._bucket_cals.items():
            cal.save(path / f"bucket_{name.replace('<', 'lt').replace('+', 'plus')}")

        meta = {
            "bucket_fallback": list(self._bucket_fallback),
            "bucket_names": list(PRICE_BUCKETS.keys()),
        }
        with open(path / "bucket_meta.json", "w") as f:
            json.dump(meta, f, indent=2)
        if self.result:
            self.result.save(path / "calibration_result.json")
        logger.info("Saved bucket-conditioned calibrator to %s", path)

    @classmethod
    def load(cls, path: Path) -> "BucketConditionedCalibrator":
        """Load fitted calibrator from disk."""
        import pickle

        cal = cls()
        cal._global_cal = DecreasingIsotonicCalibrator.load(path / "global")

        with open(path / "bucket_meta.json") as f:
            meta = json.load(f)
        cal._bucket_fallback = set(meta["bucket_fallback"])

        for name in PRICE_BUCKETS:
            safe_name = name.replace("<", "lt").replace("+", "plus")
            bucket_path = path / f"bucket_{safe_name}"
            if bucket_path.exists() and name not in cal._bucket_fallback:
                cal._bucket_cals[name] = DecreasingIsotonicCalibrator.load(bucket_path)

        cal._fitted = True
        logger.info("Loaded bucket-conditioned calibrator from %s", path)
        return cal
