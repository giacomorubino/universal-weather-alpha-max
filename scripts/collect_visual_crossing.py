#!/usr/bin/env python3
"""Collect Visual Crossing historical Tmax for all 20 Kalshi cities.

Uses the Visual Crossing API (from latarb project) to get observed daily
temperature maxima for cross-validation against Open-Meteo observations
and settlement outcomes.
"""
import json
import time
from pathlib import Path
from datetime import date, timedelta
import httpx

VC_KEY = "PJ8GKXMRRDE4VR8AUUDGG87CT"
VC_URL = "https://weather.visualcrossing.com/VisualCrossingWebServices/rest/services/timeline"

OUT_DIR = Path("/mnt/c/Users/giaco/projects/universal-weather-alpha-max/data/visual_crossing")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# All 20 Kalshi settlement cities with lat/lon
CITIES = {
    "NYC": (40.7828, -73.9653),
    "Chicago": (41.7868, -87.7522),
    "Miami": (25.7959, -80.287),
    "Austin": (30.1975, -97.6664),
    "Denver": (39.8561, -104.6737),
    "Houston": (29.6454, -95.2789),
    "Atlanta": (33.6407, -84.4277),
    "Phoenix": (33.4373, -112.0078),
    "Seattle": (47.4502, -122.3088),
    "Los Angeles": (33.9416, -118.4085),
    "Minneapolis": (44.8848, -93.2223),
    "San Francisco": (37.6213, -122.379),
    "Dallas": (32.8998, -97.0403),
    "Las Vegas": (36.084, -115.1537),
    "Washington DC": (38.8512, -77.0402),
    "Boston": (42.3656, -71.0096),
    "Philadelphia": (39.8744, -75.2424),
    "New Orleans": (29.9934, -90.258),
    "Oklahoma City": (35.3931, -97.6007),
    "San Antonio": (29.5337, -98.4698),
}

START = date(2024, 4, 1)
END = date(2026, 3, 15)


def fetch_vc(city, lat, lon, start_date, end_date, max_retries=5):
    """Fetch Visual Crossing data for a city and date range with retry on 429."""
    location = "{},{}".format(lat, lon)
    url = "{}/{}/{}/{}".format(VC_URL, location, start_date, end_date)
    params = {
        "unitGroup": "us",
        "key": VC_KEY,
        "contentType": "json",
        "include": "days",
    }

    for attempt in range(max_retries):
        try:
            resp = httpx.get(url, params=params, timeout=60)
            if resp.status_code == 429:
                wait = 30 * (attempt + 1)
                print(" [429, wait {}s]".format(wait), end="", flush=True)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 429:
                wait = 30 * (attempt + 1)
                print(" [429, wait {}s]".format(wait), end="", flush=True)
                time.sleep(wait)
                continue
            raise
    raise Exception("Max retries exceeded for {}".format(city))


print("=" * 80)
print("  VISUAL CROSSING DATA COLLECTION")
print("  Cities: {}  Period: {} to {}".format(len(CITIES), START, END))
print("=" * 80)

all_results = {}

for city, (lat, lon) in sorted(CITIES.items()):
    out_file = OUT_DIR / "{}.json".format(city.replace(" ", "_"))

    # Skip if already collected
    if out_file.exists():
        with open(out_file) as f:
            data = json.load(f)
        print("  {:20s} CACHED ({} days)".format(city, len(data)))
        all_results[city] = data
        continue

    print("  {:20s} fetching...".format(city), end="", flush=True)

    # Fetch in chunks (max 1 year per request to be safe)
    city_data = []
    chunk_start = START
    while chunk_start < END:
        chunk_end = min(chunk_start + timedelta(days=365), END)
        try:
            result = fetch_vc(city, lat, lon, chunk_start, chunk_end)
            for day in result.get("days", []):
                city_data.append({
                    "date": day["datetime"],
                    "tmax_f": day.get("tempmax"),
                    "tmin_f": day.get("tempmin"),
                    "tmean_f": day.get("temp"),
                    "humidity": day.get("humidity"),
                    "cloud_cover": day.get("cloudcover"),
                    "wind_speed": day.get("windspeed"),
                    "precip": day.get("precip"),
                    "conditions": day.get("conditions", ""),
                    "source": day.get("source", ""),
                })
        except Exception as e:
            print(" ERROR: {}".format(e))
            break
        chunk_start = chunk_end + timedelta(days=1)
        time.sleep(5)  # be polite

    # Save (even partial)
    if city_data:
        with open(out_file, "w") as f:
            json.dump(city_data, f, indent=2)

    print(" {} days".format(len(city_data)))
    all_results[city] = city_data
    time.sleep(10)  # generous gap between cities

print("\n  SUMMARY:")
for city, data in sorted(all_results.items()):
    if data:
        dates = [d["date"] for d in data]
        print("  {:20s} {} days  {} to {}".format(city, len(data), min(dates), max(dates)))

print("\n  Data saved to: {}".format(OUT_DIR))
print("=" * 80)
