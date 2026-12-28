#!/usr/bin/env python3
"""Probe Open-Meteo premium API for historical ensemble + variable data.

Tests:
1. Can we get historical ensemble members (GFS/ICON/GEM) for past dates?
2. Does the Previous Runs API give ensemble member data?
3. Does the Historical Weather API give per-member premium variables?
4. How far back can we go for each model?

This is a READ-ONLY probe — just checking what's available.
"""
import os
import sys
import json
import time
from pathlib import Path
from datetime import date, timedelta

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import httpx
import numpy as np

API_KEY = os.environ.get("OPEN_METEO_API_KEY", "")
ENSEMBLE_API = "https://customer-ensemble-api.open-meteo.com/v1/ensemble"
PREVIOUS_RUNS_API = "https://customer-previous-runs-api.open-meteo.com/v1/forecast"
HISTORICAL_API = "https://customer-archive-api.open-meteo.com/v1/archive"

# Reference: Austin
LAT, LON = 30.1975, -97.6664
TZ = "America/Chicago"

MODELS = ["ecmwf_ifs025", "gfs025", "icon_seamless", "gem_global"]
DELAY = 2.0


def probe_ensemble_historical(model, target_date):
    """Try fetching ensemble members for a past date."""
    start = (target_date - timedelta(days=1)).isoformat()
    end = (target_date + timedelta(days=1)).isoformat()
    params = {
        "latitude": LAT, "longitude": LON,
        "hourly": "temperature_2m",
        "temperature_unit": "fahrenheit",
        "start_date": start, "end_date": end,
        "models": model, "timezone": TZ,
        "apikey": API_KEY,
    }
    try:
        r = httpx.get(ENSEMBLE_API, params=params, timeout=30)
        r.raise_for_status()
        data = r.json()
        hourly = data.get("hourly", {})
        member_keys = [k for k in hourly.keys() if "member" in k]
        times = hourly.get("time", [])
        # Check if members have actual data (not all null)
        n_nonnull = 0
        if member_keys:
            vals = hourly[member_keys[0]]
            n_nonnull = sum(1 for v in vals if v is not None)
        return {
            "success": True,
            "n_member_keys": len(member_keys),
            "n_times": len(times),
            "n_nonnull": n_nonnull,
            "has_data": n_nonnull > 0,
        }
    except Exception as e:
        return {"success": False, "error": str(e)[:100]}


def probe_previous_runs(model, target_date):
    """Try the Previous Runs API for historical forecasts."""
    params = {
        "latitude": LAT, "longitude": LON,
        "hourly": "temperature_2m",
        "temperature_unit": "fahrenheit",
        "start_date": target_date.isoformat(),
        "end_date": target_date.isoformat(),
        "models": model, "timezone": TZ,
        "apikey": API_KEY,
    }
    try:
        r = httpx.get(PREVIOUS_RUNS_API, params=params, timeout=30)
        r.raise_for_status()
        data = r.json()
        hourly = data.get("hourly", {})
        all_keys = sorted(hourly.keys())
        member_keys = [k for k in all_keys if "member" in k]
        non_time_keys = [k for k in all_keys if k != "time"]
        n_nonnull = 0
        if non_time_keys:
            vals = hourly[non_time_keys[0]]
            n_nonnull = sum(1 for v in vals if v is not None)
        return {
            "success": True,
            "all_keys": non_time_keys[:10],
            "n_member_keys": len(member_keys),
            "n_total_keys": len(non_time_keys),
            "n_times": len(hourly.get("time", [])),
            "n_nonnull": n_nonnull,
            "has_members": len(member_keys) > 0,
        }
    except Exception as e:
        return {"success": False, "error": str(e)[:100]}


def probe_previous_runs_ensemble(target_date):
    """Try Previous Runs with ensemble_members parameter."""
    params = {
        "latitude": LAT, "longitude": LON,
        "hourly": "temperature_2m",
        "temperature_unit": "fahrenheit",
        "start_date": target_date.isoformat(),
        "end_date": target_date.isoformat(),
        "models": "ecmwf_ifs025",
        "timezone": TZ,
        "apikey": API_KEY,
        "past_days": 7,
    }
    try:
        r = httpx.get(PREVIOUS_RUNS_API, params=params, timeout=30)
        r.raise_for_status()
        data = r.json()
        hourly = data.get("hourly", {})
        all_keys = sorted(hourly.keys())
        member_keys = [k for k in all_keys if "member" in k]
        return {
            "success": True,
            "all_keys": all_keys[:15],
            "n_member_keys": len(member_keys),
            "n_times": len(hourly.get("time", [])),
            "has_members": len(member_keys) > 0,
        }
    except Exception as e:
        return {"success": False, "error": str(e)[:100]}


def probe_historical_api(target_date):
    """Try Historical Weather API for past observations/reanalysis."""
    params = {
        "latitude": LAT, "longitude": LON,
        "hourly": "temperature_2m",
        "temperature_unit": "fahrenheit",
        "start_date": target_date.isoformat(),
        "end_date": target_date.isoformat(),
        "timezone": TZ,
        "apikey": API_KEY,
    }
    try:
        r = httpx.get(HISTORICAL_API, params=params, timeout=30)
        r.raise_for_status()
        data = r.json()
        hourly = data.get("hourly", {})
        all_keys = sorted(hourly.keys())
        return {
            "success": True,
            "all_keys": all_keys[:15],
            "n_keys": len(all_keys),
            "n_times": len(hourly.get("time", [])),
        }
    except Exception as e:
        return {"success": False, "error": str(e)[:100]}


def probe_ensemble_with_premium_vars(model, target_date):
    """Try ensemble API with premium variables for past date."""
    start = (target_date - timedelta(days=1)).isoformat()
    end = (target_date + timedelta(days=1)).isoformat()
    params = {
        "latitude": LAT, "longitude": LON,
        "hourly": "temperature_2m,cape,cloud_cover,shortwave_radiation,dew_point_2m,wind_speed_10m",
        "temperature_unit": "fahrenheit",
        "start_date": start, "end_date": end,
        "models": model, "timezone": TZ,
        "apikey": API_KEY,
    }
    try:
        r = httpx.get(ENSEMBLE_API, params=params, timeout=30)
        r.raise_for_status()
        data = r.json()
        hourly = data.get("hourly", {})
        all_keys = sorted(hourly.keys())
        # Group by variable
        var_groups = {}
        for k in all_keys:
            if k == "time":
                continue
            base = k.split("_member")[0] if "_member" in k else k
            if base not in var_groups:
                var_groups[base] = {"member_keys": 0, "has_data": False}
            if "member" in k:
                var_groups[base]["member_keys"] += 1
                vals = hourly[k]
                if any(v is not None for v in vals):
                    var_groups[base]["has_data"] = True
        return {
            "success": True,
            "variables": {k: v for k, v in var_groups.items()},
            "n_total_keys": len(all_keys),
        }
    except Exception as e:
        return {"success": False, "error": str(e)[:100]}


def main():
    print("=" * 90)
    print("  HISTORICAL API PROBE — What data can we get for past dates?")
    print("  Reference: Austin ({}N, {}W)".format(LAT, LON))
    print("=" * 90)

    # Test dates going back
    test_dates = [
        date(2026, 3, 21),   # yesterday
        date(2026, 3, 15),   # 1 week ago
        date(2026, 3, 1),    # 3 weeks ago
        date(2026, 2, 1),    # ~7 weeks ago
        date(2025, 12, 1),   # ~4 months ago
        date(2025, 6, 1),    # ~10 months ago
        date(2025, 1, 1),    # ~15 months ago
        date(2024, 6, 1),    # ~21 months ago
        date(2024, 1, 1),    # ~27 months ago
    ]

    # ── 1. Ensemble API with past dates ──
    print("\n  1. ENSEMBLE API — can we fetch historical members?")
    print("  " + "-" * 80)
    for model in MODELS:
        print(f"\n  Model: {model}")
        for td in test_dates[:5]:  # test first 5
            time.sleep(DELAY)
            result = probe_ensemble_historical(model, td)
            status = "DATA" if result.get("has_data") else "EMPTY" if result.get("success") else "FAIL"
            n = result.get("n_member_keys", 0)
            nn = result.get("n_nonnull", 0)
            print(f"    {td}: {status} | {n} members, {nn} non-null values")

    # ── 2. Previous Runs API ──
    print("\n\n  2. PREVIOUS RUNS API — historical forecasts")
    print("  " + "-" * 80)
    for model in MODELS[:2]:  # just test ECMWF and GFS
        print(f"\n  Model: {model}")
        for td in test_dates[:5]:
            time.sleep(DELAY)
            result = probe_previous_runs(model, td)
            if result.get("success"):
                print(f"    {td}: {result.get('n_total_keys', 0)} keys, "
                      f"{result.get('n_member_keys', 0)} members, "
                      f"has_members={result.get('has_members')}, "
                      f"keys={result.get('all_keys', [])[:5]}")
            else:
                print(f"    {td}: FAIL — {result.get('error', '?')}")

    # ── 3. Previous Runs with past_days ──
    print("\n\n  3. PREVIOUS RUNS API — with past_days=7")
    print("  " + "-" * 80)
    time.sleep(DELAY)
    result = probe_previous_runs_ensemble(date(2026, 3, 22))
    if result.get("success"):
        print(f"    Keys: {result.get('all_keys', [])}")
        print(f"    Members: {result.get('n_member_keys', 0)}")
        print(f"    Times: {result.get('n_times', 0)}")
    else:
        print(f"    FAIL: {result.get('error', '?')}")

    # ── 4. Ensemble API with premium variables for past dates ──
    print("\n\n  4. ENSEMBLE API — premium variables for historical dates")
    print("  " + "-" * 80)
    for td in [date(2026, 3, 21), date(2026, 3, 1), date(2025, 12, 1)]:
        time.sleep(DELAY)
        result = probe_ensemble_with_premium_vars("ecmwf_ifs025", td)
        if result.get("success"):
            print(f"\n    ECMWF @ {td}:")
            for var, info in result.get("variables", {}).items():
                has = "DATA" if info["has_data"] else "EMPTY"
                print(f"      {var:<30s} {info['member_keys']:>3d} members  {has}")
        else:
            print(f"    {td}: FAIL — {result.get('error', '?')}")

    # ── 5. Historical Weather API ──
    print("\n\n  5. HISTORICAL WEATHER API (ERA5/reanalysis)")
    print("  " + "-" * 80)
    for td in [date(2025, 6, 1), date(2024, 1, 1), date(2020, 1, 1)]:
        time.sleep(DELAY)
        result = probe_historical_api(td)
        if result.get("success"):
            print(f"    {td}: {result.get('n_keys', 0)} keys, "
                  f"{result.get('n_times', 0)} times, "
                  f"keys={result.get('all_keys', [])[:8]}")
        else:
            print(f"    {td}: FAIL — {result.get('error', '?')}")

    print("\n" + "=" * 90)
    print("  PROBE COMPLETE")
    print("=" * 90)


if __name__ == "__main__":
    main()
