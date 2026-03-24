#!/usr/bin/env python3
"""Test paid Open-Meteo API and inspect available data."""
import sys
import json
from pathlib import Path
from datetime import date

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import httpx
import numpy as np
from uwam.forecasts.tmax_extractor import ENSEMBLE_API, ENSEMBLE_API_KEY, extract_member_tmax_v3

print("=" * 80)
print("  PAID API TEST")
print("  URL: {}".format(ENSEMBLE_API))
print("  Key: {}...".format(ENSEMBLE_API_KEY[:6]))
print("=" * 80)

# 1. Raw API call to inspect full response structure
print("\n[1] Raw API call (NYC, Mar 22)...")
r = httpx.get(ENSEMBLE_API, params={
    "latitude": 40.7828, "longitude": -73.9653,
    "hourly": "temperature_2m",
    "temperature_unit": "fahrenheit",
    "start_date": "2026-03-21", "end_date": "2026-03-23",
    "models": "ecmwf_ifs025",
    "timezone": "America/New_York",
    "apikey": ENSEMBLE_API_KEY,
}, timeout=20)

print("  Status: {}".format(r.status_code))
if r.status_code != 200:
    print("  FAILED: {}".format(r.text[:500]))
    sys.exit(1)

data = r.json()
print("  Top-level keys: {}".format(list(data.keys())))

# Show metadata
for k in data:
    if k != "hourly":
        print("  {}: {}".format(k, str(data[k])[:200]))

hourly = data.get("hourly", {})
member_keys = sorted([k for k in hourly if "member" in k])
non_member_keys = [k for k in hourly if "member" not in k and k != "time"]
times = hourly.get("time", [])

print("\n  Hourly data:")
print("    Time points: {}".format(len(times)))
if times:
    print("    Range: {} -> {}".format(times[0], times[-1]))
print("    Member columns: {}".format(len(member_keys)))
if member_keys:
    print("    Members: {}, ..., {}".format(member_keys[0], member_keys[-1]))
print("    Non-member columns: {}".format(non_member_keys))

# 2. Check what EXTRA hourly variables are available
print("\n[2] Checking available hourly variables...")
r2 = httpx.get(ENSEMBLE_API, params={
    "latitude": 40.7828, "longitude": -73.9653,
    "hourly": "temperature_2m,wind_speed_10m,relative_humidity_2m,precipitation,surface_pressure,cloud_cover,shortwave_radiation",
    "temperature_unit": "fahrenheit",
    "start_date": "2026-03-22", "end_date": "2026-03-22",
    "models": "ecmwf_ifs025",
    "timezone": "America/New_York",
    "apikey": ENSEMBLE_API_KEY,
}, timeout=20)

if r2.status_code == 200:
    d2 = r2.json()
    h2 = d2.get("hourly", {})
    # Group by variable
    vars_found = set()
    for k in h2:
        if k == "time":
            continue
        base = k.split("_member")[0] if "_member" in k else k
        vars_found.add(base)
    print("  Available variables: {}".format(sorted(vars_found)))
    print("  (each with per-member columns)")
else:
    print("  Extra vars request failed: {}".format(r2.status_code))

# 3. Check available models
print("\n[3] Checking available ensemble models...")
for model in ["ecmwf_ifs025", "ecmwf_ifs04", "gfs025", "gfs05", "icon_seamless_eps", "gem_global_ensemble"]:
    try:
        r3 = httpx.get(ENSEMBLE_API, params={
            "latitude": 40.7828, "longitude": -73.9653,
            "hourly": "temperature_2m",
            "start_date": "2026-03-22", "end_date": "2026-03-22",
            "models": model,
            "apikey": ENSEMBLE_API_KEY,
        }, timeout=10)
        if r3.status_code == 200:
            d3 = r3.json()
            h3 = d3.get("hourly", {})
            n_members = len([k for k in h3 if "member" in k])
            print("  {:<25s} OK — {} members".format(model, n_members))
        else:
            print("  {:<25s} FAILED ({})".format(model, r3.status_code))
    except Exception as e:
        print("  {:<25s} ERROR: {}".format(model, e))

# 4. Test V3 extraction pipeline
print("\n[4] Testing V3 extraction pipeline (NYC, Mar 22)...")
members = extract_member_tmax_v3(
    lat=40.7828, lon=-73.9653,
    target_date=date(2026, 3, 22),
    timezone="America/New_York",
)
if members is not None:
    valid = members[np.isfinite(members)]
    print("  SUCCESS: {} members, mean={:.1f}F, std={:.1f}F, range=[{:.1f}, {:.1f}]F".format(
        len(valid), np.mean(valid), np.std(valid), np.min(valid), np.max(valid)))
else:
    print("  FAILED: extract returned None")

print("\n" + "=" * 80)
print("  API TEST COMPLETE")
print("=" * 80)
