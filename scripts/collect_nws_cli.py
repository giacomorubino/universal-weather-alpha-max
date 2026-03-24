#!/usr/bin/env python3
"""Collect NWS CLI (Daily Climate Report) data — THE EXACT Kalshi settlement source.

IEM endpoint: https://mesonet.agron.iastate.edu/json/cli.py
This returns the official NWS daily climate data including the certified
daily high temperature that Kalshi uses for contract settlement.

Free, no API key, back to 2003.
"""
import json
import time
from pathlib import Path
import httpx

IEM_CLI_URL = "https://mesonet.agron.iastate.edu/json/cli.py"
OUT_DIR = Path("/mnt/c/Users/giaco/projects/universal-weather-alpha-max/data/nws_cli")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Station mapping: city -> (ICAO, IEM station code)
# Kalshi uses these specific NWS stations for settlement
STATIONS = {
    "NYC":            ("KNYC", "KNYC"),
    "Chicago":        ("KMDW", "KMDW"),
    "Miami":          ("KMIA", "KMIA"),
    "Austin":         ("KAUS", "KAUS"),
    "Denver":         ("KDEN", "KDEN"),
    "Houston":        ("KHOU", "KHOU"),
    "Atlanta":        ("KATL", "KATL"),
    "Phoenix":        ("KPHX", "KPHX"),
    "Seattle":        ("KSEA", "KSEA"),
    "Los Angeles":    ("KLAX", "KLAX"),
    "Minneapolis":    ("KMSP", "KMSP"),
    "San Francisco":  ("KSFO", "KSFO"),
    "Dallas":         ("KDFW", "KDFW"),
    "Las Vegas":      ("KLAS", "KLAS"),
    "Washington DC":  ("KDCA", "KDCA"),
    "Boston":         ("KBOS", "KBOS"),
    "Philadelphia":   ("KPHL", "KPHL"),
    "New Orleans":    ("KMSY", "KMSY"),
    "Oklahoma City":  ("KOKC", "KOKC"),
    "San Antonio":    ("KSAT", "KSAT"),
}

YEARS = [2024, 2025, 2026]

print("=" * 80)
print("  NWS CLI DATA COLLECTION — OFFICIAL KALSHI SETTLEMENT SOURCE")
print("  {} cities × {} years".format(len(STATIONS), len(YEARS)))
print("=" * 80)

all_data = {}

for city, (icao, station_code) in sorted(STATIONS.items()):
    safe_name = city.replace(" ", "_")
    out_file = OUT_DIR / "{}.json".format(safe_name)

    if out_file.exists():
        with open(out_file) as f:
            data = json.load(f)
        if len(data) > 300:
            print("  {:20s} CACHED ({} days)".format(city, len(data)))
            all_data[city] = data
            continue

    print("  {:20s} ({}) fetching...".format(city, station_code), end="", flush=True)

    city_data = []
    for year in YEARS:
        try:
            resp = httpx.get(IEM_CLI_URL, params={
                "station": station_code,
                "year": year,
                "fmt": "json",
            }, timeout=30)
            resp.raise_for_status()
            result = resp.json()

            results = result.get("results", [])
            for r in results:
                # CLI data has 'high' field = official NWS daily high (already rounded)
                high = r.get("high")
                if high is not None:
                    city_data.append({
                        "date": r.get("valid", ""),
                        "high_f": high,
                        "low_f": r.get("low"),
                        "precip": r.get("precip"),
                        "snow": r.get("snow"),
                        "station": station_code,
                    })
        except Exception as e:
            print(" [ERR yr={}: {}]".format(year, e), end="")
        time.sleep(0.5)

    # Filter to our date range
    city_data = [d for d in city_data if d["date"] >= "2024-04-01"]

    with open(out_file, "w") as f:
        json.dump(city_data, f, indent=2)

    print(" {} days".format(len(city_data)))
    all_data[city] = city_data
    time.sleep(1)

# Summary
print("\n  SUMMARY:")
print("  {:>20s} {:>6s} {:>12s} {:>12s} {:>8s}".format(
    "City", "Days", "Start", "End", "Station"))
print("  " + "-" * 65)
for city, data in sorted(all_data.items()):
    if data:
        dates = [d["date"] for d in data]
        station = data[0].get("station", "?") if data else "?"
        print("  {:>20s} {:>6d} {:>12s} {:>12s} {:>8s}".format(
            city, len(data), min(dates), max(dates), station))

total = sum(len(d) for d in all_data.values())
print("\n  Total: {} observation-days across {} cities".format(total, len(all_data)))
print("  Data saved to: {}".format(OUT_DIR))
print("=" * 80)
