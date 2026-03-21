"""Calibration drift monitoring — detect when the calibrator goes stale.

Tracks rolling calibration error over recent windows and flags drift
by city, price bucket, and globally. Designed to run after each
settlement batch to catch regime changes early.

Alert thresholds:
  - Global calibration error > 10pp in any rolling window → ALERT
  - Any city calibration error > 15pp (with n >= 20) → CITY_ALERT
  - Any price bucket error > 12pp (with n >= 30) → BUCKET_ALERT
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date

import numpy as np

logger = logging.getLogger(__name__)

# Alert thresholds (percentage points)
GLOBAL_ALERT_PP = 10.0
CITY_ALERT_PP = 15.0
BUCKET_ALERT_PP = 12.0

# Minimum samples for meaningful drift detection
MIN_SAMPLES_GLOBAL = 30
MIN_SAMPLES_CITY = 20
MIN_SAMPLES_BUCKET = 30

# Rolling window sizes (calendar days)
ROLLING_WINDOWS = [30, 60, 90]


@dataclass
class DriftAlert:
    """One drift alert."""
    level: str           # "global", "city", "bucket"
    segment: str         # "global", city name, or bucket name
    window_days: int
    n_samples: int
    predicted_mean: float
    actual_mean: float
    cal_error_pp: float
    threshold_pp: float

    @property
    def is_alert(self) -> bool:
        return self.cal_error_pp > self.threshold_pp


@dataclass
class DriftReport:
    """Complete drift monitoring report."""
    as_of_date: date
    n_total_samples: int
    alerts: list[DriftAlert] = field(default_factory=list)
    global_windows: dict[int, dict] = field(default_factory=dict)
    city_drift: dict[str, dict] = field(default_factory=dict)
    bucket_drift: dict[str, dict] = field(default_factory=dict)

    @property
    def has_alerts(self) -> bool:
        return any(a.is_alert for a in self.alerts)

    @property
    def n_alerts(self) -> int:
        return sum(1 for a in self.alerts if a.is_alert)

    def summary(self) -> str:
        lines = [f"Drift report as of {self.as_of_date} (n={self.n_total_samples})"]
        if not self.has_alerts:
            lines.append("  No drift alerts.")
        else:
            lines.append(f"  {self.n_alerts} ALERT(S):")
            for a in self.alerts:
                if a.is_alert:
                    lines.append(
                        f"    [{a.level}] {a.segment} ({a.window_days}d): "
                        f"error={a.cal_error_pp:.1f}pp > {a.threshold_pp:.0f}pp "
                        f"(pred={a.predicted_mean:.3f} vs actual={a.actual_mean:.3f}, "
                        f"n={a.n_samples})"
                    )
        return "\n".join(lines)


def compute_drift_report(
    dates: np.ndarray,
    frac_in: np.ndarray,
    predicted_p_yes: np.ndarray,
    actual_settled_yes: np.ndarray,
    yes_prices: np.ndarray | None = None,
    cities: np.ndarray | None = None,
    as_of: date | None = None,
) -> DriftReport:
    """Compute calibration drift report.

    Args:
        dates: array of event dates
        frac_in: array of frac_in values (for context)
        predicted_p_yes: array of calibrator predictions P(YES)
        actual_settled_yes: array of actual 0/1 outcomes
        yes_prices: optional, for price-bucket drift
        cities: optional, for city-level drift
        as_of: reference date (default: max of dates)

    Returns:
        DriftReport with alerts and per-segment diagnostics.
    """
    dates = np.asarray(dates)
    predicted = np.asarray(predicted_p_yes, dtype=float)
    actual = np.asarray(actual_settled_yes, dtype=float)

    if as_of is None:
        as_of = max(dates)

    report = DriftReport(as_of_date=as_of, n_total_samples=len(dates))

    # Global rolling windows
    for window in ROLLING_WINDOWS:
        cutoff = _date_minus_days(as_of, window)
        mask = dates >= cutoff
        n = int(np.sum(mask))

        if n < MIN_SAMPLES_GLOBAL:
            report.global_windows[window] = {
                "n": n, "status": "insufficient_data"
            }
            continue

        pred_mean = float(np.mean(predicted[mask]))
        act_mean = float(np.mean(actual[mask]))
        cal_error = abs(pred_mean - act_mean) * 100

        report.global_windows[window] = {
            "n": n,
            "predicted_mean": round(pred_mean, 4),
            "actual_mean": round(act_mean, 4),
            "cal_error_pp": round(cal_error, 2),
        }

        alert = DriftAlert(
            level="global", segment="global", window_days=window,
            n_samples=n, predicted_mean=pred_mean, actual_mean=act_mean,
            cal_error_pp=cal_error, threshold_pp=GLOBAL_ALERT_PP,
        )
        report.alerts.append(alert)

    # City-level drift (90-day window only)
    if cities is not None:
        cities_arr = np.asarray(cities)
        cutoff_90 = _date_minus_days(as_of, 90)
        recent_mask = dates >= cutoff_90

        for city in np.unique(cities_arr):
            city_mask = recent_mask & (cities_arr == city)
            n = int(np.sum(city_mask))

            if n < MIN_SAMPLES_CITY:
                continue

            pred_mean = float(np.mean(predicted[city_mask]))
            act_mean = float(np.mean(actual[city_mask]))
            cal_error = abs(pred_mean - act_mean) * 100

            report.city_drift[str(city)] = {
                "n": n,
                "predicted_mean": round(pred_mean, 4),
                "actual_mean": round(act_mean, 4),
                "cal_error_pp": round(cal_error, 2),
            }

            alert = DriftAlert(
                level="city", segment=str(city), window_days=90,
                n_samples=n, predicted_mean=pred_mean, actual_mean=act_mean,
                cal_error_pp=cal_error, threshold_pp=CITY_ALERT_PP,
            )
            report.alerts.append(alert)

    # Price-bucket drift (90-day window only)
    if yes_prices is not None:
        prices = np.asarray(yes_prices, dtype=float)
        cutoff_90 = _date_minus_days(as_of, 90)
        recent_mask = dates >= cutoff_90

        buckets = {
            "<15c": (0.0, 0.15),
            "15-30c": (0.15, 0.30),
            "30-50c": (0.30, 0.50),
            "50c+": (0.50, 1.01),
        }

        for bname, (lo, hi) in buckets.items():
            bucket_mask = recent_mask & (prices >= lo) & (prices < hi)
            n = int(np.sum(bucket_mask))

            if n < MIN_SAMPLES_BUCKET:
                continue

            pred_mean = float(np.mean(predicted[bucket_mask]))
            act_mean = float(np.mean(actual[bucket_mask]))
            cal_error = abs(pred_mean - act_mean) * 100

            report.bucket_drift[bname] = {
                "n": n,
                "predicted_mean": round(pred_mean, 4),
                "actual_mean": round(act_mean, 4),
                "cal_error_pp": round(cal_error, 2),
            }

            alert = DriftAlert(
                level="bucket", segment=bname, window_days=90,
                n_samples=n, predicted_mean=pred_mean, actual_mean=act_mean,
                cal_error_pp=cal_error, threshold_pp=BUCKET_ALERT_PP,
            )
            report.alerts.append(alert)

    if report.has_alerts:
        logger.warning("Drift alerts detected:\n%s", report.summary())
    else:
        logger.info("No drift alerts (as of %s, n=%d)", as_of, len(dates))

    return report


def _date_minus_days(d: date, days: int) -> date:
    """Subtract calendar days from a date."""
    from datetime import timedelta
    return d - timedelta(days=days)
