#!/usr/bin/env python3
"""Collect deterministic Previous Runs history for ECMWF, ICON, GEM.

Open-Meteo Previous Runs API gives deterministic (non-ensemble) forecasts
going back to ~Jan 2024. This gives us:
  - Mean-level skill comparison for 3 models across ~700 dates
  - Premium variable history (CAPE, cloud, radiation, dew point, etc.)
  - Enough for Phase 4.5A (forecast skill) and 4.5G (premium variable research)

GFS is NOT available through Previous Runs (empirically verified).

Output:
    data/previous_runs/{model_id}/{city}.parquet

Each parquet has columns:
    date, temperature_2m (hourly Tmax extraction),
    plus premium variables (cape, cloud_cover, etc.)

Usage (WSL):
    python scripts/collect_previous_runs.py                    # all models, all cities
    python scripts/collect_previous_runs.py --model ecmwf_ifs025  # one model
    python scripts/collect_previous_runs.py --city Austin      # one city
    python scripts/collect_previous_runs.py --start 2025-01-01 # from specific date
"""
import sys
import json
import time
import argparse
import math
from pathlib import Path
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import httpx
import numpy as np
import pandas as pd

from uwam.config.env import open_meteo_api_key
from uwam.stations.registry import StationRegistry

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "previous_runs"
API_KEY = open_meteo_api_key()
PREVIOUS_RUNS_API = "https://customer-previous-runs-api.open-meteo.com/v1/forecast"

# Models available in Previous Runs (GFS NOT available — empirically verified)
AVAILABLE_MODELS = ["ecmwf_ifs025", "icon_seamless", "gem_global"]

# Cities — exclude Boston/Phoenix (production exclusions)
CITIES_EXCLUDE = {"Boston", "Phoenix"}

# Variables to collect
HOURLY_VARS = [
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
]

# Rate limiting — Previous Runs is heavier, be conservative
DELAY_BETWEEN_CALLS = 1.0
CHUNK_DAYS = 30  # fetch 30 days per API call


def fetch_chunk(model_id, lat, lon, tz, start_date, end_date):
    """Fetch one chunk of Previous Runs data."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(HOURLY_VARS),
        "temperature_unit": "fahrenheit",
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "models": model_id,
        "timezone": tz,
        "apikey": API_KEY,
    }
    try:
        r = httpx.get(PREVIOUS_RUNS_API, params=params, timeout=60)
        r.raise_for_status()
        return r.json(), None
    except Exception as e:
        return None, str(e)[:100]


def extract_daily_from_hourly(hourly_data, tz_name, dates_in_range):
    """Extract daily Tmax and daily-mean premium variables from hourly data.

    For temperature: take the max within settlement window (LST midnight-to-midnight).
    For other variables: take the daily mean during daylight hours (6AM-8PM local).
    """
    from uwam.contracts.settlement_window import settlement_window_hours_utc

    times = hourly_data.get("time", [])
    if not times:
        return []

    # Parse all hourly timestamps
    local_tz = ZoneInfo(tz_name)
    utc_tz = ZoneInfo("UTC")
    hour_datetimes = []
    for t in times:
        dt = datetime.fromisoformat(t).replace(tzinfo=local_tz)
        hour_datetimes.append(dt)

    # Get all variable arrays
    temp = hourly_data.get("temperature_2m", [None] * len(times))
    var_arrays = {}
    for var in HOURLY_VARS:
        if var != "temperature_2m" and var in hourly_data:
            var_arrays[var] = hourly_data[var]

    # Extract daily values
    rows = []
    for target in dates_in_range:
        # Settlement window for Tmax
        try:
            sw_start, sw_end = settlement_window_hours_utc(tz_name, target)
        except Exception:
            continue

        # Find hourly indices within settlement window
        window_indices = []
        for i, dt in enumerate(hour_datetimes):
            dt_utc = dt.astimezone(utc_tz)
            if sw_start <= dt_utc < sw_end:
                window_indices.append(i)

        if not window_indices:
            continue

        # Tmax = max temperature in settlement window
        window_temps = [temp[i] for i in window_indices if i < len(temp) and temp[i] is not None]
        tmax = max(window_temps) if window_temps else None

        # Daily mean of premium variables (daytime hours: local 6AM-8PM)
        # Use settlement window indices as proxy for daytime
        row = {"date": target, "tmax_forecast": tmax}
        for var, arr in var_arrays.items():
            vals = [arr[i] for i in window_indices if i < len(arr) and arr[i] is not None]
            if vals:
                if var in ("cape", "precipitation", "wind_gusts_10m"):
                    row[f"{var}_max"] = max(vals)
                    row[f"{var}_mean"] = sum(vals) / len(vals)
                else:
                    row[f"{var}_mean"] = sum(vals) / len(vals)
            else:
                if var in ("cape", "precipitation", "wind_gusts_10m"):
                    row[f"{var}_max"] = None
                    row[f"{var}_mean"] = None
                else:
                    row[f"{var}_mean"] = None

        rows.append(row)

    return rows


def collect_model_city(model_id, city, station, start_date, end_date):
    """Collect full history for one model-city pair."""
    all_rows = []
    current = start_date

    while current <= end_date:
        chunk_end = min(current + timedelta(days=CHUNK_DAYS - 1), end_date)

        raw, error = fetch_chunk(
            model_id, station.lat, station.lon, station.tz,
            current, chunk_end,
        )

        if raw is None:
            print(f"      {current} → {chunk_end}: FAIL — {error}")
            current = chunk_end + timedelta(days=1)
            time.sleep(DELAY_BETWEEN_CALLS)
            continue

        hourly = raw.get("hourly", {})
        # Check if data actually exists
        temp_vals = hourly.get("temperature_2m", [])
        n_nonnull = sum(1 for v in temp_vals if v is not None)

        if n_nonnull == 0:
            print(f"      {current} → {chunk_end}: EMPTY (no data)")
            current = chunk_end + timedelta(days=1)
            time.sleep(DELAY_BETWEEN_CALLS)
            continue

        # Extract daily values
        dates_in_range = []
        d = current
        while d <= chunk_end:
            dates_in_range.append(d)
            d += timedelta(days=1)

        rows = extract_daily_from_hourly(hourly, station.tz, dates_in_range)
        n_valid = sum(1 for r in rows if r.get("tmax_forecast") is not None)
        all_rows.extend(rows)

        print(f"      {current} → {chunk_end}: {n_valid}/{len(dates_in_range)} days with data")

        current = chunk_end + timedelta(days=1)
        time.sleep(DELAY_BETWEEN_CALLS)

    return all_rows


def main():
    parser = argparse.ArgumentParser(description="Collect Previous Runs deterministic history")
    parser.add_argument("--model", type=str, default=None, choices=AVAILABLE_MODELS)
    parser.add_argument("--city", type=str, default=None)
    parser.add_argument("--start", type=str, default="2024-04-01",
                        help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, default=None,
                        help="End date (default: yesterday)")
    args = parser.parse_args()

    models = [args.model] if args.model else AVAILABLE_MODELS
    start_date = date.fromisoformat(args.start)
    end_date = date.fromisoformat(args.end) if args.end else date.today() - timedelta(days=1)

    all_cities = [c for c in StationRegistry.all_cities() if c not in CITIES_EXCLUDE]
    if args.city:
        all_cities = [args.city]

    total_days = (end_date - start_date).days + 1
    total_chunks = math.ceil(total_days / CHUNK_DAYS)

    print("=" * 90)
    print("  PREVIOUS RUNS DETERMINISTIC HISTORY COLLECTION")
    print(f"  Models: {', '.join(models)}")
    print(f"  Cities: {len(all_cities)}")
    print(f"  Date range: {start_date} → {end_date} ({total_days} days)")
    print(f"  Chunks per city: ~{total_chunks} ({CHUNK_DAYS}-day chunks)")
    print(f"  Variables: {len(HOURLY_VARS)}")
    print(f"  Est. API calls: ~{len(models) * len(all_cities) * total_chunks}")
    print("=" * 90)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for model_id in models:
        model_dir = OUTPUT_DIR / model_id
        model_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n  Model: {model_id}")
        print(f"  {'─' * 70}")

        for city in sorted(all_cities):
            station = StationRegistry.get(city)
            if station is None:
                print(f"    {city}: NO STATION")
                continue

            out_path = model_dir / f"{city.replace(' ', '_')}.parquet"

            # Check if we already have data (incremental collection)
            existing_end = None
            if out_path.exists():
                try:
                    existing = pd.read_parquet(out_path)
                    if len(existing) > 0 and "date" in existing.columns:
                        existing_end = pd.to_datetime(existing["date"]).max().date()
                        if existing_end >= end_date:
                            print(f"    {city}: already complete ({len(existing)} rows)")
                            continue
                        # Resume from day after last existing
                        city_start = existing_end + timedelta(days=1)
                        print(f"    {city}: resuming from {city_start} ({len(existing)} existing)")
                    else:
                        city_start = start_date
                except Exception:
                    city_start = start_date
            else:
                city_start = start_date

            print(f"    {city}: collecting {city_start} → {end_date}...")
            rows = collect_model_city(model_id, city, station, city_start, end_date)

            if not rows:
                print(f"    {city}: no data collected")
                continue

            df_new = pd.DataFrame(rows)
            df_new["date"] = pd.to_datetime(df_new["date"])
            df_new["city"] = city
            df_new["model"] = model_id

            # Merge with existing if applicable
            if existing_end and out_path.exists():
                try:
                    df_old = pd.read_parquet(out_path)
                    df = pd.concat([df_old, df_new], ignore_index=True)
                    df = df.drop_duplicates(subset=["date"], keep="last")
                    df = df.sort_values("date").reset_index(drop=True)
                except Exception:
                    df = df_new
            else:
                df = df_new

            n_valid = df["tmax_forecast"].notna().sum()
            df.to_parquet(out_path, index=False)
            print(f"    {city}: saved {len(df)} rows ({n_valid} with Tmax) → {out_path.name}")

    # Summary
    print("\n" + "=" * 90)
    print("  COLLECTION COMPLETE")
    for model_id in models:
        model_dir = OUTPUT_DIR / model_id
        n_files = len(list(model_dir.glob("*.parquet")))
        total_rows = 0
        for f in model_dir.glob("*.parquet"):
            try:
                total_rows += len(pd.read_parquet(f))
            except Exception:
                pass
        print(f"  {model_id}: {n_files} cities, {total_rows} total rows")
    print("=" * 90)


if __name__ == "__main__":
    main()
