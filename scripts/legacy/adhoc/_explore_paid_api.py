#!/usr/bin/env python3
"""Deep exploration of paid Open-Meteo API — what new data do we get?

Systematically probes:
1. All available ensemble models + member counts
2. All available hourly variables per model
3. Multi-model comparison for same city/date
4. Forecast run metadata (initialization time, model version)
5. Historical ensemble availability (how far back?)
6. Forecast horizon (how far forward?)
7. Temporal resolution options
8. Pressure level data
9. Per-member distribution analysis across models
"""
import sys
import json
from pathlib import Path
from datetime import date, timedelta

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import httpx
import numpy as np
from uwam.forecasts.tmax_extractor import ENSEMBLE_API, ENSEMBLE_API_KEY

def api_call(params, timeout=20):
    params["apikey"] = ENSEMBLE_API_KEY
    r = httpx.get(ENSEMBLE_API, params=params, timeout=timeout)
    return r

print("=" * 100)
print("  PAID API DEEP EXPLORATION")
print("=" * 100)

# ══════════════════════════════════════════════════════════════════
# 1. ALL ENSEMBLE MODELS — members, resolution, coverage
# ══════════════════════════════════════════════════════════════════
print("\n[1] ALL ENSEMBLE MODELS")
print("-" * 100)

models_to_test = [
    "ecmwf_ifs025", "ecmwf_ifs04",
    "gfs025", "gfs05",
    "icon_seamless_eps", "icon_d2_eps", "icon_eu_eps",
    "gem_global_ensemble",
    "bom_access_global_ensemble",
    "ukmo_seamless",
    "metno_nordic_pp",
    "jma_gsm",
]

model_info = {}
for model in models_to_test:
    try:
        r = api_call({
            "latitude": 40.7828, "longitude": -73.9653,
            "hourly": "temperature_2m",
            "start_date": "2026-03-22", "end_date": "2026-03-22",
            "models": model,
        }, timeout=15)
        if r.status_code == 200:
            d = r.json()
            h = d.get("hourly", {})
            members = sorted([k for k in h if "member" in k])
            has_det = "temperature_2m" in h  # deterministic control run
            times = h.get("time", [])
            model_info[model] = {
                "n_members": len(members),
                "has_deterministic": has_det,
                "hours": len(times),
                "lat": d.get("latitude"),
                "lon": d.get("longitude"),
                "elevation": d.get("elevation"),
            }
            det_str = "+det" if has_det else ""
            print("  {:<30s} {:>3d} members {} | {} hours | elev={:.0f}m".format(
                model, len(members), det_str, len(times), d.get("elevation", 0)))
        else:
            err = r.json() if r.content else {}
            print("  {:<30s} FAILED {} — {}".format(model, r.status_code, err.get("reason", "")[:80]))
    except Exception as e:
        print("  {:<30s} ERROR: {}".format(model, str(e)[:80]))

# ══════════════════════════════════════════════════════════════════
# 2. ALL AVAILABLE VARIABLES — per model
# ══════════════════════════════════════════════════════════════════
print("\n[2] ALL AVAILABLE HOURLY VARIABLES (ECMWF IFS025)")
print("-" * 100)

all_vars = [
    "temperature_2m", "temperature_80m", "temperature_120m",
    "relative_humidity_2m",
    "dew_point_2m",
    "apparent_temperature",
    "wind_speed_10m", "wind_speed_80m", "wind_speed_120m",
    "wind_direction_10m", "wind_direction_80m", "wind_direction_120m",
    "wind_gusts_10m",
    "precipitation", "rain", "snowfall",
    "snow_depth",
    "cloud_cover", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high",
    "shortwave_radiation", "direct_radiation", "diffuse_radiation",
    "direct_normal_irradiance",
    "surface_pressure", "pressure_msl",
    "cape", "lifted_index",
    "visibility",
    "et0_fao_evapotranspiration",
    "vapour_pressure_deficit",
    "soil_temperature_0_to_10cm",
    "soil_moisture_0_to_10cm",
    "weather_code",
    "sunshine_duration",
    "freezing_level_height",
    "snow_depth_water_equivalent",
    "total_column_integrated_water_vapour",
    "temperature_1000hPa", "temperature_850hPa", "temperature_500hPa",
    "geopotential_height_500hPa", "geopotential_height_850hPa",
    "wind_speed_850hPa", "wind_speed_500hPa",
]

available_vars = []
unavailable_vars = []

# Test in batches of 5
for i in range(0, len(all_vars), 5):
    batch = all_vars[i:i+5]
    try:
        r = api_call({
            "latitude": 40.7828, "longitude": -73.9653,
            "hourly": ",".join(batch),
            "start_date": "2026-03-22", "end_date": "2026-03-22",
            "models": "ecmwf_ifs025",
        }, timeout=15)
        if r.status_code == 200:
            h = r.json().get("hourly", {})
            for v in batch:
                # Check if we got member columns for this variable
                v_members = [k for k in h if v in k and "member" in k]
                v_det = v in h
                if v_members or v_det:
                    available_vars.append((v, len(v_members), v_det))
                else:
                    unavailable_vars.append(v)
        else:
            # Try individually
            for v in batch:
                try:
                    r2 = api_call({
                        "latitude": 40.7828, "longitude": -73.9653,
                        "hourly": v,
                        "start_date": "2026-03-22", "end_date": "2026-03-22",
                        "models": "ecmwf_ifs025",
                    }, timeout=10)
                    if r2.status_code == 200:
                        h2 = r2.json().get("hourly", {})
                        v_mem = [k for k in h2 if v in k and "member" in k]
                        available_vars.append((v, len(v_mem), v in h2))
                    else:
                        unavailable_vars.append(v)
                except Exception:
                    unavailable_vars.append(v)
    except Exception:
        for v in batch:
            unavailable_vars.append(v)

print("  AVAILABLE ({} variables):".format(len(available_vars)))
for v, n_mem, has_det in sorted(available_vars):
    det_str = "+det" if has_det else ""
    print("    {:<45s} {:>3d} members {}".format(v, n_mem, det_str))

print("\n  NOT AVAILABLE: {}".format(len(unavailable_vars)))
for v in sorted(unavailable_vars):
    print("    {}".format(v))

# ══════════════════════════════════════════════════════════════════
# 3. MULTI-MODEL COMPARISON — same city, same date
# ══════════════════════════════════════════════════════════════════
print("\n[3] MULTI-MODEL COMPARISON — Austin, Mar 22")
print("-" * 100)

target_models = ["ecmwf_ifs025", "gfs025", "gfs05", "icon_seamless_eps", "gem_global_ensemble"]
print("  {:<25s} {:>5s} {:>7s} {:>7s} {:>7s} {:>7s} {:>12s}".format(
    "Model", "N", "Mean", "Std", "Min", "Max", "Range"))

for model in target_models:
    if model not in model_info or model_info[model]["n_members"] == 0:
        continue
    try:
        r = api_call({
            "latitude": 30.1975, "longitude": -97.6664,
            "hourly": "temperature_2m",
            "temperature_unit": "fahrenheit",
            "start_date": "2026-03-22", "end_date": "2026-03-22",
            "models": model,
            "timezone": "America/Chicago",
        })
        if r.status_code == 200:
            h = r.json().get("hourly", {})
            members = sorted([k for k in h if "member" in k])
            # Get afternoon max (hours 12-18 local ~ peak temp)
            times = h.get("time", [])
            afternoon_idx = [i for i, t in enumerate(times) if "T12:" in t or "T13:" in t or
                            "T14:" in t or "T15:" in t or "T16:" in t or "T17:" in t]
            if not afternoon_idx:
                afternoon_idx = list(range(len(times)))

            member_maxes = []
            for mk in members:
                vals = h[mk]
                pm_vals = [vals[i] for i in afternoon_idx if vals[i] is not None]
                if pm_vals:
                    member_maxes.append(max(pm_vals))

            if member_maxes:
                arr = np.array(member_maxes)
                print("  {:<25s} {:>5d} {:>6.1f}F {:>6.1f}F {:>6.1f}F {:>6.1f}F {:>5.1f}-{:.1f}F".format(
                    model, len(arr), np.mean(arr), np.std(arr),
                    np.min(arr), np.max(arr), np.min(arr), np.max(arr)))
    except Exception as e:
        print("  {:<25s} ERROR: {}".format(model, str(e)[:60]))

# ══════════════════════════════════════════════════════════════════
# 4. FORECAST HORIZON — how far out can we see?
# ══════════════════════════════════════════════════════════════════
print("\n[4] FORECAST HORIZON — ECMWF IFS025")
print("-" * 100)

today = date(2026, 3, 22)
for days_ahead in [1, 2, 3, 5, 7, 10, 15]:
    target = today + timedelta(days=days_ahead)
    try:
        r = api_call({
            "latitude": 40.7828, "longitude": -73.9653,
            "hourly": "temperature_2m",
            "temperature_unit": "fahrenheit",
            "start_date": target.isoformat(), "end_date": target.isoformat(),
            "models": "ecmwf_ifs025",
        }, timeout=10)
        if r.status_code == 200:
            h = r.json().get("hourly", {})
            members = [k for k in h if "member" in k]
            times = h.get("time", [])
            if members and times:
                # Check if data has values or all nulls
                first_member = h[members[0]]
                non_null = sum(1 for v in first_member if v is not None)
                print("  D+{:<3d} {} — {} members, {}/{} non-null hours".format(
                    days_ahead, target, len(members), non_null, len(times)))
            else:
                print("  D+{:<3d} {} — no data".format(days_ahead, target))
        else:
            print("  D+{:<3d} {} — FAILED ({})".format(days_ahead, target, r.status_code))
    except Exception as e:
        print("  D+{:<3d} {} — ERROR: {}".format(days_ahead, target, str(e)[:60]))

# ══════════════════════════════════════════════════════════════════
# 5. HISTORICAL AVAILABILITY — how far back?
# ══════════════════════════════════════════════════════════════════
print("\n[5] HISTORICAL ENSEMBLE AVAILABILITY — ECMWF IFS025")
print("-" * 100)

for days_back in [1, 3, 7, 14, 30, 60, 90]:
    target = today - timedelta(days=days_back)
    try:
        r = api_call({
            "latitude": 40.7828, "longitude": -73.9653,
            "hourly": "temperature_2m",
            "start_date": target.isoformat(), "end_date": target.isoformat(),
            "models": "ecmwf_ifs025",
        }, timeout=10)
        if r.status_code == 200:
            h = r.json().get("hourly", {})
            members = [k for k in h if "member" in k]
            first_member = h.get(members[0], []) if members else []
            non_null = sum(1 for v in first_member if v is not None) if first_member else 0
            print("  D-{:<3d} {} — {} members, {}/{} non-null".format(
                days_back, target, len(members), non_null, len(first_member)))
        else:
            print("  D-{:<3d} {} — FAILED ({})".format(days_back, target, r.status_code))
    except Exception as e:
        print("  D-{:<3d} {} — ERROR: {}".format(days_back, target, str(e)[:60]))

# ══════════════════════════════════════════════════════════════════
# 6. PREVIOUS MODEL RUNS — can we get specific init times?
# ══════════════════════════════════════════════════════════════════
print("\n[6] PREVIOUS MODEL RUNS / INIT TIMES")
print("-" * 100)

# Try past_days parameter
try:
    r = api_call({
        "latitude": 40.7828, "longitude": -73.9653,
        "hourly": "temperature_2m",
        "models": "ecmwf_ifs025",
        "past_days": 2,
        "forecast_days": 1,
    }, timeout=15)
    if r.status_code == 200:
        d = r.json()
        h = d.get("hourly", {})
        times = h.get("time", [])
        print("  past_days=2: {} time points, range {} -> {}".format(
            len(times), times[0] if times else "?", times[-1] if times else "?"))
    else:
        print("  past_days=2: FAILED ({})".format(r.status_code))
except Exception as e:
    print("  past_days: ERROR: {}".format(e))

# Try previous_day parameter
for param in ["past_runs", "model_run", "run"]:
    try:
        r = api_call({
            "latitude": 40.7828, "longitude": -73.9653,
            "hourly": "temperature_2m",
            "models": "ecmwf_ifs025",
            "start_date": "2026-03-22", "end_date": "2026-03-22",
            param: "00",
        }, timeout=10)
        if r.status_code == 200:
            print("  {}='00': accepted (may or may not affect output)".format(param))
        else:
            print("  {}='00': rejected ({})".format(param, r.status_code))
    except Exception as e:
        print("  {}: ERROR".format(param))

# ══════════════════════════════════════════════════════════════════
# 7. MULTI-MODEL SPREAD — dispersion comparison for our cities
# ══════════════════════════════════════════════════════════════════
print("\n[7] MULTI-MODEL DISPERSION — All position cities, Mar 22")
print("-" * 100)

cities = {
    "Austin": (30.1975, -97.6664, "America/Chicago"),
    "Dallas": (32.8998, -97.0403, "America/Chicago"),
    "Washington": (38.8512, -77.0402, "America/New_York"),
    "Philadelphia": (39.8744, -75.2424, "America/New_York"),
}

multi_models = ["ecmwf_ifs025", "gfs025", "icon_seamless_eps"]

for city, (lat, lon, tz) in cities.items():
    print("\n  {}:".format(city))
    means = []
    stds = []
    for model in multi_models:
        if model not in model_info or model_info[model]["n_members"] == 0:
            continue
        try:
            r = api_call({
                "latitude": lat, "longitude": lon,
                "hourly": "temperature_2m",
                "temperature_unit": "fahrenheit",
                "start_date": "2026-03-22", "end_date": "2026-03-22",
                "models": model,
                "timezone": tz,
            })
            if r.status_code == 200:
                h = r.json().get("hourly", {})
                members = sorted([k for k in h if "member" in k])
                times = h.get("time", [])
                afternoon_idx = [i for i, t in enumerate(times) if any(
                    "T{}:".format(hr) in t for hr in range(12, 19))]
                if not afternoon_idx:
                    afternoon_idx = list(range(len(times)))

                member_maxes = []
                for mk in members:
                    vals = h[mk]
                    pm_vals = [vals[i] for i in afternoon_idx if vals[i] is not None]
                    if pm_vals:
                        member_maxes.append(max(pm_vals))

                if member_maxes:
                    arr = np.array(member_maxes)
                    means.append(np.mean(arr))
                    stds.append(np.std(arr))
                    print("    {:<20s} {:>3d} members  mean={:.1f}F  std={:.1f}F  range=[{:.1f}, {:.1f}]".format(
                        model, len(arr), np.mean(arr), np.std(arr), np.min(arr), np.max(arr)))
        except Exception as e:
            print("    {:<20s} ERROR: {}".format(model, str(e)[:60]))

    if len(means) > 1:
        model_spread = max(means) - min(means)
        avg_intra = np.mean(stds)
        print("    --- Inter-model spread: {:.1f}F | Avg intra-model std: {:.1f}F".format(
            model_spread, avg_intra))
        if model_spread > 2 * avg_intra:
            print("    *** LARGE inter-model disagreement — signal quality reduced ***")

print("\n" + "=" * 100)
print("  EXPLORATION COMPLETE")
print("=" * 100)
