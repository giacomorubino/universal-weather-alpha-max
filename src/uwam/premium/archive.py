"""Premium data archival — reproducibility layer.

Archives every premium API response for future backtesting.
Without this, multi-model ensemble history is lost forever.

Structure:
    data/premium_archive/
        {model_id}/
            {city}/
                {yyyy-mm-dd}/
                    {fetch_timestamp}.json

Each archive file contains:
    - Full raw API response
    - Request metadata (params, model_id, station info)
    - Extracted member Tmax values
    - Response hash for dedup detection
"""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from uwam.premium.fetcher import ModelFetchResult, MultiModelResult

logger = logging.getLogger(__name__)


def _sanitize_filename(s: str) -> str:
    """Make string safe for filenames."""
    return s.replace(":", "-").replace(" ", "_").replace("/", "_")


def archive_model_result(
    result: ModelFetchResult,
    raw_json: dict | None,
    request_params: dict | None,
    archive_dir: Path,
    station_meta: dict | None = None,
) -> Path | None:
    """Archive one model fetch result.

    Args:
        result: ModelFetchResult from fetcher.
        raw_json: Raw API response JSON (None if fetch failed).
        request_params: API request parameters.
        archive_dir: Root archive directory (e.g. data/premium_archive/).
        station_meta: Station metadata (lat, lon, tz, elevation).

    Returns:
        Path to the written archive file, or None on error.
    """
    model_dir = archive_dir / result.model_id / _sanitize_filename(result.city) / result.target_date
    model_dir.mkdir(parents=True, exist_ok=True)

    ts = _sanitize_filename(result.fetch_ts_utc[:19])  # trim to seconds
    filepath = model_dir / f"{ts}.json"

    # Build archive record
    record = {
        "archive_version": "1.0",
        "archived_at_utc": datetime.now(ZoneInfo("UTC")).isoformat(),
        "model_id": result.model_id,
        "city": result.city,
        "target_date": result.target_date,
        "fetch_ts_utc": result.fetch_ts_utc,
        "success": result.success,
        "n_members": result.n_members,
        "member_keys": result.member_keys,
        "hourly_count": result.hourly_count,
        "window_count": result.window_count,
        "native_resolution": result.native_resolution,
        "raw_hourly_keys": result.raw_hourly_keys,
        "response_hash": result.raw_response_hash,
        "ens_mean": float(result.ens_mean) if result.ens_mean == result.ens_mean else None,
        "ens_std": float(result.ens_std) if result.ens_std == result.ens_std else None,
        "error": result.error,
    }

    if request_params:
        record["request_params"] = request_params
    if station_meta:
        record["station"] = station_meta

    # Include extracted Tmax values
    if result.member_tmax is not None:
        record["member_tmax"] = [
            float(v) if v == v else None  # NaN check
            for v in result.member_tmax
        ]

    # Include raw response if available (full hourly data for future research)
    if raw_json is not None:
        record["raw_response"] = raw_json

    # Check for existing file with same hash (idempotent archival)
    if filepath.exists():
        try:
            existing = json.loads(filepath.read_text())
            if existing.get("response_hash") == result.raw_response_hash:
                logger.debug("Archive already exists with same hash: %s", filepath)
                return filepath
            # Different hash — append timestamp suffix
            filepath = model_dir / f"{ts}_{result.raw_response_hash[:8]}.json"
            logger.warning("Hash mismatch for %s, writing to %s", result.model_id, filepath.name)
        except Exception:
            pass

    try:
        filepath.write_text(json.dumps(record, indent=2, default=str))
        logger.info("Archived %s/%s/%s → %s", result.model_id, result.city,
                     result.target_date, filepath.name)
        return filepath
    except Exception as e:
        logger.error("Failed to archive %s: %s", filepath, e)
        return None


def archive_multi_model_result(
    multi: MultiModelResult,
    raw_responses: dict[str, dict | None],
    request_params_by_model: dict[str, dict] | None,
    archive_dir: Path,
    station_meta: dict | None = None,
) -> list[Path]:
    """Archive all model results from a multi-model fetch.

    Args:
        multi: MultiModelResult from fetcher.
        raw_responses: {model_id: raw_json} for each model.
        request_params_by_model: {model_id: params} for each model.
        archive_dir: Root archive directory.
        station_meta: Station metadata.

    Returns:
        List of archive file paths written.
    """
    paths = []
    for model_id, result in multi.results.items():
        raw = raw_responses.get(model_id)
        params = request_params_by_model.get(model_id) if request_params_by_model else None
        path = archive_model_result(
            result=result,
            raw_json=raw,
            request_params=params,
            archive_dir=archive_dir,
            station_meta=station_meta,
        )
        if path:
            paths.append(path)
    return paths


def load_archived_result(filepath: Path) -> dict:
    """Load an archived result."""
    return json.loads(filepath.read_text())


def list_archived_dates(
    archive_dir: Path,
    model_id: str,
    city: str,
) -> list[str]:
    """List all archived dates for a model-city pair."""
    city_dir = archive_dir / model_id / _sanitize_filename(city)
    if not city_dir.exists():
        return []
    return sorted([
        d.name for d in city_dir.iterdir()
        if d.is_dir() and len(d.name) == 10  # yyyy-mm-dd
    ])


def archive_integrity_check(archive_dir: Path) -> dict:
    """Check archive integrity: counts, missing data, hash consistency.

    Returns summary dict with:
        - total_files: int
        - by_model: {model_id: {cities: int, dates: int, files: int}}
        - issues: list of strings describing problems found
    """
    summary = {"total_files": 0, "by_model": {}, "issues": []}

    if not archive_dir.exists():
        summary["issues"].append("Archive directory does not exist")
        return summary

    for model_dir in sorted(archive_dir.iterdir()):
        if not model_dir.is_dir():
            continue
        model_id = model_dir.name
        model_info = {"cities": 0, "dates": 0, "files": 0}

        for city_dir in sorted(model_dir.iterdir()):
            if not city_dir.is_dir():
                continue
            model_info["cities"] += 1

            for date_dir in sorted(city_dir.iterdir()):
                if not date_dir.is_dir():
                    continue
                model_info["dates"] += 1

                for f in date_dir.glob("*.json"):
                    model_info["files"] += 1
                    summary["total_files"] += 1

                    # Spot check: valid JSON
                    try:
                        data = json.loads(f.read_text())
                        if not data.get("model_id"):
                            summary["issues"].append(f"Missing model_id: {f}")
                        if not data.get("member_tmax") and data.get("success"):
                            summary["issues"].append(f"Success but no member_tmax: {f}")
                    except json.JSONDecodeError:
                        summary["issues"].append(f"Invalid JSON: {f}")

        summary["by_model"][model_id] = model_info

    return summary
