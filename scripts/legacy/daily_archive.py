#!/usr/bin/env python3
"""Daily multi-model ensemble archival — CRITICAL, RUN EVERY DAY.

Open-Meteo ensemble API only keeps member data for ~D-1.
Older dates return empty arrays. Every day not archived is
data permanently lost.

Archives 4 production models × all 17 cities × tomorrow's date.
Also archives premium variables (CAPE, cloud, radiation, etc.)
for future Phase 5 regime-aware correction.

Should run daily between 6-10 AM ET (after 00z ensemble updates).

Usage (WSL):
    python scripts/daily_archive.py              # tomorrow
    python scripts/daily_archive.py --yesterday  # yesterday (if missed)

Automation:
    crontab -e
    0 7 * * * cd /mnt/c/Users/giaco/projects/universal-weather-alpha-max && \
      .wsl_venv/bin/python scripts/daily_archive.py >> data/premium_archive/archive.log 2>&1
"""
import sys
import json
import time
import argparse
from pathlib import Path
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import httpx

from uwam.premium.model_metadata import PRODUCTION_MODELS
from uwam.premium.fetcher import (
    ENSEMBLE_API, ENSEMBLE_API_KEY,
    fetch_model_ensemble, extract_model_tmax,
)
from uwam.stations.registry import StationRegistry

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_DIR = ROOT / "data" / "premium_archive"
DELAY_BETWEEN = 1.5

# Premium variables to archive (per-member)
PREMIUM_HOURLY = [
    "temperature_2m",
    "cape",
    "cloud_cover",
    "cloud_cover_low",
    "cloud_cover_high",
    "shortwave_radiation",
    "dew_point_2m",
    "relative_humidity_2m",
    "precipitation",
    "vapour_pressure_deficit",
    "wind_speed_10m",
    "wind_gusts_10m",
    "surface_pressure",
    "soil_temperature_0_to_10cm",
    "soil_moisture_0_to_10cm",
]

PREMIUM_PRESSURE = [
    "temperature_850hPa",
    "temperature_500hPa",
    "geopotential_height_500hPa",
]

CITIES_EXCLUDE = {"Boston", "Phoenix"}  # match production exclusions


def _sanitize(s):
    return s.replace(":", "-").replace(" ", "_").replace("/", "_")


def archive_one(model_id, city, station, target_date, include_premium_vars=True):
    """Fetch and archive one model-city-date."""
    hourly_vars = list(PREMIUM_HOURLY) if include_premium_vars else ["temperature_2m"]
    if include_premium_vars:
        hourly_vars.extend(PREMIUM_PRESSURE)

    start = (target_date - timedelta(days=1)).isoformat()
    end = (target_date + timedelta(days=1)).isoformat()

    params = {
        "latitude": station.lat,
        "longitude": station.lon,
        "hourly": ",".join(hourly_vars),
        "temperature_unit": "fahrenheit",
        "start_date": start,
        "end_date": end,
        "models": model_id,
        "timezone": station.tz,
        "apikey": ENSEMBLE_API_KEY,
    }

    try:
        r = httpx.get(ENSEMBLE_API, params=params, timeout=30)
        r.raise_for_status()
        raw = r.json()
    except Exception as e:
        return {"success": False, "error": str(e)[:100]}

    # Check if data is actually present (not all null)
    hourly = raw.get("hourly", {})
    member_keys = [k for k in hourly.keys() if k.startswith("temperature_2m_member")]
    n_nonnull = 0
    if member_keys:
        vals = hourly[member_keys[0]]
        n_nonnull = sum(1 for v in vals if v is not None)

    if n_nonnull == 0:
        return {"success": False, "error": "all member values null (data expired)"}

    # Also extract Tmax for quick reference
    tmax_result = extract_model_tmax(
        raw_json=raw, model_id=model_id, city=city,
        target_date=target_date, timezone=station.tz,
    )

    # Build archive record
    ts = datetime.now(ZoneInfo("UTC")).isoformat()
    record = {
        "archive_version": "2.0",
        "archived_at_utc": ts,
        "model_id": model_id,
        "city": city,
        "target_date": target_date.isoformat(),
        "station": {"lat": station.lat, "lon": station.lon, "tz": station.tz},
        "request_params": {k: v for k, v in params.items() if k != "apikey"},
        "n_members": len(member_keys),
        "n_nonnull": n_nonnull,
        "n_hourly_steps": len(hourly.get("time", [])),
        "variables_requested": hourly_vars,
        "variables_returned": sorted([k.split("_member")[0] for k in hourly.keys()
                                       if "_member" in k]),
        "tmax_summary": {
            "ens_mean": round(tmax_result.ens_mean, 2) if np.isfinite(tmax_result.ens_mean) else None,
            "ens_std": round(tmax_result.ens_std, 2) if np.isfinite(tmax_result.ens_std) else None,
        },
        "raw_response": raw,
    }

    if tmax_result.member_tmax is not None:
        record["member_tmax"] = [
            round(float(v), 2) if np.isfinite(v) else None
            for v in tmax_result.member_tmax
        ]

    # Save
    out_dir = ARCHIVE_DIR / model_id / _sanitize(city) / target_date.isoformat()
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_safe = _sanitize(ts[:19])
    out_path = out_dir / f"{ts_safe}.json"
    out_path.write_text(json.dumps(record, indent=2, default=str))

    return {
        "success": True,
        "path": str(out_path),
        "n_members": len(member_keys),
        "n_nonnull": n_nonnull,
        "ens_mean": record["tmax_summary"]["ens_mean"],
    }


def main():
    parser = argparse.ArgumentParser(description="Daily multi-model ensemble archival")
    parser.add_argument("--yesterday", action="store_true",
                        help="Archive yesterday's data (if today was missed)")
    parser.add_argument("--date", type=str, default=None,
                        help="Specific date to archive (YYYY-MM-DD)")
    args = parser.parse_args()

    if args.date:
        target = date.fromisoformat(args.date)
    elif args.yesterday:
        target = date.today() - timedelta(days=1)
    else:
        target = date.today() + timedelta(days=1)

    now = datetime.now(ZoneInfo("America/New_York"))
    print("=" * 90)
    print("  DAILY MULTI-MODEL ENSEMBLE ARCHIVE")
    print("  Time: {}".format(now.strftime("%I:%M:%S %p ET")))
    print("  Target: {}".format(target))
    print("  Models: {}".format(", ".join(PRODUCTION_MODELS)))
    print("  Archive: {}".format(ARCHIVE_DIR))
    print("=" * 90)

    cities = [c for c in StationRegistry.all_cities() if c not in CITIES_EXCLUDE]
    total = len(PRODUCTION_MODELS) * len(cities)
    success = 0
    failed = 0

    for model_id in PRODUCTION_MODELS:
        print("\n  Model: {}".format(model_id))
        for city in sorted(cities):
            station = StationRegistry.get(city)
            if station is None:
                continue
            time.sleep(DELAY_BETWEEN)
            result = archive_one(model_id, city, station, target)
            if result["success"]:
                success += 1
                print("    {:<18s} OK  {} members, mean={:.1f}F".format(
                    city, result["n_members"],
                    result["ens_mean"] if result["ens_mean"] else 0))
            else:
                failed += 1
                print("    {:<18s} FAIL: {}".format(city, result["error"][:50]))

    print("\n" + "=" * 90)
    print("  ARCHIVE COMPLETE: {}/{} succeeded, {} failed".format(success, total, failed))
    print("  Data: {}".format(ARCHIVE_DIR))
    print("=" * 90)


if __name__ == "__main__":
    main()
