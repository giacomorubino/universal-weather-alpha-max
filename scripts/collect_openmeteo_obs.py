#!/usr/bin/env python3
"""Collect Open-Meteo Archive historical observed Tmax for all 20 cities.

Uses the FREE Open-Meteo Archive API (ERA5-derived) — no key, no rate limit.
This gives us complete observed Tmax for Apr 2024 - Mar 2026 to cross-validate
settlements and measure ensemble bias.
"""
import json
import time
from pathlib import Path
from datetime import date
import httpx

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OUT_DIR = Path("/mnt/c/Users/giaco/projects/universal-weather-alpha-max/data/observations_complete")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Timezones per city (for proper daily aggregation)
CITIES = {
    "NYC": (40.7828, -73.9653, "America/New_York"),
    "Chicago": (41.7868, -87.7522, "America/Chicago"),
    "Miami": (25.7959, -80.287, "America/New_York"),
    "Austin": (30.1975, -97.6664, "America/Chicago"),
    "Denver": (39.8561, -104.6737, "America/Denver"),
    "Houston": (29.6454, -95.2789, "America/Chicago"),
    "Atlanta": (33.6407, -84.4277, "America/New_York"),
    "Phoenix": (33.4373, -112.0078, "America/Phoenix"),
    "Seattle": (47.4502, -122.3088, "America/Los_Angeles"),
    "Los Angeles": (33.9416, -118.4085, "America/Los_Angeles"),
    "Minneapolis": (44.8848, -93.2223, "America/Chicago"),
    "San Francisco": (37.6213, -122.379, "America/Los_Angeles"),
    "Dallas": (32.8998, -97.0403, "America/Chicago"),
    "Las Vegas": (36.084, -115.1537, "America/Los_Angeles"),
    "Washington DC": (38.8512, -77.0402, "America/New_York"),
    "Boston": (42.3656, -71.0096, "America/New_York"),
    "Philadelphia": (39.8744, -75.2424, "America/New_York"),
    "New Orleans": (29.9934, -90.258, "America/Chicago"),
    "Oklahoma City": (35.3931, -97.6007, "America/Chicago"),
    "San Antonio": (29.5337, -98.4698, "America/Chicago"),
}

# ERA5 lag is ~5 days, so go up to 5 days ago
START = "2024-04-01"
END = "2026-03-19"  # ERA5 should have up to ~Mar 19

print("=" * 80)
print("  OPEN-METEO ARCHIVE — HISTORICAL OBSERVED TMAX")
print("  {} cities | {} to {}".format(len(CITIES), START, END))
print("=" * 80)

all_data = {}

for city, (lat, lon, tz) in sorted(CITIES.items()):
    safe_name = city.replace(" ", "_")
    out_file = OUT_DIR / "{}.json".format(safe_name)

    if out_file.exists():
        with open(out_file) as f:
            data = json.load(f)
        if len(data) > 600:
            print("  {:20s} CACHED ({} days)".format(city, len(data)))
            all_data[city] = data
            continue

    print("  {:20s} fetching...".format(city), end="", flush=True)

    try:
        resp = httpx.get(ARCHIVE_URL, params={
            "latitude": lat,
            "longitude": lon,
            "start_date": START,
            "end_date": END,
            "daily": "temperature_2m_max,temperature_2m_min,temperature_2m_mean",
            "temperature_unit": "fahrenheit",
            "timezone": tz,
        }, timeout=60)
        resp.raise_for_status()
        result = resp.json()

        daily = result.get("daily", {})
        dates = daily.get("time", [])
        tmax = daily.get("temperature_2m_max", [])
        tmin = daily.get("temperature_2m_min", [])
        tmean = daily.get("temperature_2m_mean", [])

        records = []
        for i, d in enumerate(dates):
            records.append({
                "date": d,
                "tmax_f": tmax[i] if i < len(tmax) else None,
                "tmin_f": tmin[i] if i < len(tmin) else None,
                "tmean_f": tmean[i] if i < len(tmean) else None,
            })

        with open(out_file, "w") as f:
            json.dump(records, f, indent=2)

        print(" {} days".format(len(records)))
        all_data[city] = records

    except Exception as e:
        print(" ERROR: {}".format(e))

    time.sleep(1)

# Summary
print("\n  SUMMARY:")
print("  {:20s} {:>6s} {:>12s} {:>12s}".format("City", "Days", "Start", "End"))
print("  " + "-" * 55)
for city, data in sorted(all_data.items()):
    if data:
        dates = [d["date"] for d in data if d["date"]]
        print("  {:20s} {:>6d} {:>12s} {:>12s}".format(
            city, len(data), min(dates), max(dates)))

print("\n  Data saved to: {}".format(OUT_DIR))
print("=" * 80)
