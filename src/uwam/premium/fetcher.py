"""Multi-model ensemble fetcher for premium Open-Meteo API.

Fetches hourly temperature_2m (and optional extra variables) from
multiple ensemble models. Handles rate limiting, retries, and
metadata extraction.

IMPORTANT: The premium API interpolates some models to 1-hourly
from native 3-hourly. This module tracks which resolution is
native vs interpolated per model so downstream code does not
apply V3 quadratic interpolation blindly on already-interpolated data.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import numpy as np

from uwam.config.env import open_meteo_api_key
from uwam.premium.model_metadata import (
    ALL_MODELS, PRODUCTION_MODELS, ModelSpec, TemporalResolution,
)

logger = logging.getLogger(__name__)

ENSEMBLE_API = "https://customer-ensemble-api.open-meteo.com/v1/ensemble"
ENSEMBLE_API_KEY = open_meteo_api_key()

# Rate limiting
DEFAULT_DELAY_BETWEEN_CALLS = 1.0  # seconds
RETRY_DELAY = 10.0
MAX_RETRIES = 2


@dataclass
class ModelFetchResult:
    """Result of fetching one model for one city-date."""
    model_id: str
    city: str
    target_date: str
    fetch_ts_utc: str
    success: bool

    # Member data
    member_tmax: np.ndarray | None = None  # shape (n_members,)
    n_members: int = 0
    member_keys: list[str] = field(default_factory=list)

    # Metadata
    hourly_count: int = 0           # total hourly steps returned
    window_count: int = 0           # steps inside settlement window
    native_resolution: str = "unknown"

    # Raw response (for archival)
    raw_hourly_keys: list[str] = field(default_factory=list)
    raw_response_hash: str = ""

    # Statistics
    ens_mean: float = np.nan
    ens_std: float = np.nan
    ens_min: float = np.nan
    ens_max: float = np.nan

    # Error info
    error: str = ""

    def to_dict(self) -> dict:
        """Serializable dict (numpy arrays → lists)."""
        d = {
            "model_id": self.model_id,
            "city": self.city,
            "target_date": self.target_date,
            "fetch_ts_utc": self.fetch_ts_utc,
            "success": self.success,
            "n_members": self.n_members,
            "member_keys": self.member_keys,
            "hourly_count": self.hourly_count,
            "window_count": self.window_count,
            "native_resolution": self.native_resolution,
            "raw_hourly_keys": self.raw_hourly_keys,
            "ens_mean": float(self.ens_mean) if np.isfinite(self.ens_mean) else None,
            "ens_std": float(self.ens_std) if np.isfinite(self.ens_std) else None,
            "ens_min": float(self.ens_min) if np.isfinite(self.ens_min) else None,
            "ens_max": float(self.ens_max) if np.isfinite(self.ens_max) else None,
            "error": self.error,
        }
        if self.member_tmax is not None:
            d["member_tmax"] = [
                float(v) if np.isfinite(v) else None
                for v in self.member_tmax
            ]
        return d


@dataclass
class MultiModelResult:
    """Result of fetching all models for one city-date."""
    city: str
    target_date: str
    fetch_ts_utc: str
    results: dict[str, ModelFetchResult] = field(default_factory=dict)

    @property
    def n_models_ok(self) -> int:
        return sum(1 for r in self.results.values() if r.success)

    @property
    def model_means(self) -> dict[str, float]:
        return {
            mid: r.ens_mean for mid, r in self.results.items()
            if r.success and np.isfinite(r.ens_mean)
        }

    @property
    def model_stds(self) -> dict[str, float]:
        return {
            mid: r.ens_std for mid, r in self.results.items()
            if r.success and np.isfinite(r.ens_std)
        }

    def to_dict(self) -> dict:
        return {
            "city": self.city,
            "target_date": self.target_date,
            "fetch_ts_utc": self.fetch_ts_utc,
            "n_models_ok": self.n_models_ok,
            "results": {k: v.to_dict() for k, v in self.results.items()},
        }


def fetch_model_ensemble(
    model_id: str,
    lat: float,
    lon: float,
    target_date: date,
    timezone: str,
    timeout: float = 30.0,
    extra_hourly: list[str] | None = None,
) -> tuple[dict | None, list[str]]:
    """Fetch raw hourly ensemble from one model. Returns (response_json, errors).

    Args:
        model_id: Open-Meteo model parameter (e.g. "ecmwf_ifs025").
        lat, lon: Station coordinates.
        target_date: Target settlement date.
        timezone: IANA timezone.
        timeout: HTTP timeout in seconds.
        extra_hourly: Additional hourly variables to request
                      (e.g. ["cape", "cloud_cover"]).

    Returns:
        (json_dict, error_list) — json_dict is None on failure.
    """
    hourly_vars = ["temperature_2m"]
    if extra_hourly:
        hourly_vars.extend(extra_hourly)

    start = (target_date - timedelta(days=1)).isoformat()
    end = (target_date + timedelta(days=1)).isoformat()

    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(hourly_vars),
        "temperature_unit": "fahrenheit",
        "start_date": start,
        "end_date": end,
        "models": model_id,
        "timezone": timezone,
    }
    if ENSEMBLE_API_KEY:
        params["apikey"] = ENSEMBLE_API_KEY

    errors = []
    for attempt in range(MAX_RETRIES + 1):
        try:
            r = httpx.get(ENSEMBLE_API, params=params, timeout=timeout)
            r.raise_for_status()
            return r.json(), errors
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 429:
                errors.append(f"429 Too Many Requests (attempt {attempt+1})")
                if attempt < MAX_RETRIES:
                    time.sleep(RETRY_DELAY * (attempt + 1))
                    continue
            errors.append(f"HTTP {e.response.status_code}: {e}")
            return None, errors
        except Exception as e:
            errors.append(f"Request failed: {e}")
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY)
                continue
            return None, errors

    return None, errors


def extract_model_tmax(
    raw_json: dict,
    model_id: str,
    city: str,
    target_date: date,
    timezone: str,
    apply_v3_interpolation: bool = True,
) -> ModelFetchResult:
    """Extract per-member Tmax from raw API response.

    Applies settlement window and optionally V3 quadratic interpolation.

    IMPORTANT: For models with interpolated hourly data (GFS, ICON, GEM),
    V3 quadratic interpolation should be used cautiously. The interpolation
    is less meaningful when the input is already API-interpolated from 3h.
    This function marks the resolution but does not refuse — the caller
    must decide based on the model's native_resolution.
    """
    from uwam.contracts.settlement_window import settlement_window_hours_utc
    from uwam.features.tmax_interpolation import quadratic_interp_peak

    now_utc = datetime.now(ZoneInfo("UTC")).isoformat()
    result = ModelFetchResult(
        model_id=model_id,
        city=city,
        target_date=target_date.isoformat(),
        fetch_ts_utc=now_utc,
        success=False,
    )

    hourly = raw_json.get("hourly", {})
    times = hourly.get("time", [])
    if not times:
        result.error = "no time array in response"
        return result

    result.hourly_count = len(times)
    result.raw_hourly_keys = sorted(hourly.keys())

    # Compute response hash for dedup/archival
    hash_input = json.dumps(
        {k: hourly.get(k) for k in sorted(hourly.keys())},
        sort_keys=True, default=str
    ).encode()
    result.raw_response_hash = hashlib.sha256(hash_input).hexdigest()[:16]

    # Parse times
    local_tz = ZoneInfo(timezone)
    hours = []
    for t in times:
        dt = datetime.fromisoformat(t).replace(tzinfo=local_tz)
        hours.append(dt)

    # Settlement window
    sw_start_utc, sw_end_utc = settlement_window_hours_utc(timezone, target_date)
    window_indices = []
    for i, h in enumerate(hours):
        h_utc = h.astimezone(ZoneInfo("UTC"))
        if sw_start_utc <= h_utc < sw_end_utc:
            window_indices.append(i)

    result.window_count = len(window_indices)
    if not window_indices:
        result.error = "no hours in settlement window"
        return result

    window_hours = np.arange(len(window_indices), dtype=float)

    # Extract member columns
    member_keys = sorted([
        k for k in hourly.keys()
        if k.startswith("temperature_2m_member") and k != "time"
    ])
    result.member_keys = member_keys
    result.n_members = len(member_keys)

    if not member_keys:
        result.error = "no member columns found"
        return result

    # Determine native resolution
    spec = ALL_MODELS.get(model_id)
    if spec:
        result.native_resolution = spec.doc_native_resolution.value
    else:
        result.native_resolution = "unknown"

    # Extract per-member Tmax
    members_tmax = []
    for mk in member_keys:
        vals = hourly[mk]
        member_window = np.array(
            [vals[i] if vals[i] is not None else np.nan for i in window_indices],
            dtype=float,
        )

        if np.all(np.isnan(member_window)):
            members_tmax.append(np.nan)
            continue

        if apply_v3_interpolation and len(member_window) >= 3:
            interp_max, raw_max, _ = quadratic_interp_peak(
                window_hours, member_window
            )
            members_tmax.append(interp_max)
        else:
            members_tmax.append(float(np.nanmax(member_window)))

    result.member_tmax = np.array(members_tmax, dtype=float)
    valid = result.member_tmax[np.isfinite(result.member_tmax)]

    if len(valid) < 5:
        result.error = f"too few valid members ({len(valid)})"
        return result

    result.ens_mean = float(np.mean(valid))
    result.ens_std = float(np.std(valid))
    result.ens_min = float(np.min(valid))
    result.ens_max = float(np.max(valid))
    result.success = True

    return result


def fetch_multi_model(
    city: str,
    lat: float,
    lon: float,
    target_date: date,
    timezone: str,
    model_ids: list[str] | None = None,
    delay_between: float = DEFAULT_DELAY_BETWEEN_CALLS,
    apply_v3_interpolation: bool = True,
    extra_hourly: list[str] | None = None,
) -> MultiModelResult:
    """Fetch ensemble from multiple models for one city-date.

    Args:
        city: City name.
        lat, lon: Station coordinates.
        target_date: Target settlement date.
        timezone: IANA timezone.
        model_ids: List of model IDs to fetch. Defaults to PRODUCTION_MODELS.
        delay_between: Seconds between API calls (rate limiting).
        apply_v3_interpolation: Whether to apply quadratic peak interpolation.
        extra_hourly: Additional hourly variables to request.

    Returns:
        MultiModelResult with per-model results.
    """
    if model_ids is None:
        model_ids = list(PRODUCTION_MODELS)

    now_utc = datetime.now(ZoneInfo("UTC")).isoformat()
    multi = MultiModelResult(
        city=city,
        target_date=target_date.isoformat(),
        fetch_ts_utc=now_utc,
    )

    for i, model_id in enumerate(model_ids):
        if i > 0:
            time.sleep(delay_between)

        logger.info("Fetching %s for %s %s...", model_id, city, target_date)

        raw, errors = fetch_model_ensemble(
            model_id=model_id,
            lat=lat, lon=lon,
            target_date=target_date,
            timezone=timezone,
            extra_hourly=extra_hourly,
        )

        if raw is None:
            result = ModelFetchResult(
                model_id=model_id,
                city=city,
                target_date=target_date.isoformat(),
                fetch_ts_utc=now_utc,
                success=False,
                error="; ".join(errors),
            )
        else:
            result = extract_model_tmax(
                raw_json=raw,
                model_id=model_id,
                city=city,
                target_date=target_date,
                timezone=timezone,
                apply_v3_interpolation=apply_v3_interpolation,
            )
            if errors:
                result.audit_notes = errors  # type: ignore[attr-defined]

        multi.results[model_id] = result
        status = "OK" if result.success else f"FAIL: {result.error}"
        logger.info("  %s: %s (n=%d, mean=%.1f, std=%.1f)",
                     model_id, status, result.n_members,
                     result.ens_mean if np.isfinite(result.ens_mean) else 0,
                     result.ens_std if np.isfinite(result.ens_std) else 0)

    return multi
