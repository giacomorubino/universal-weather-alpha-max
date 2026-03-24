#!/usr/bin/env python3
"""Check if fresh ensemble data is available for Mar 23.

ECMWF runs at 00z, 06z, 12z, 18z. Open-Meteo recommends waiting
~10 min after model update for data to propagate.

12z run (~noon UTC = 8 AM ET) should be available by ~12:30 PM ET.
18z run (~6 PM UTC = 2 PM ET) should be available by ~2:10 PM ET.

We compare current fetch against our earlier archived data to see
if the forecast has updated.
"""
import sys
import json
from pathlib import Path
from datetime import date, datetime
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from uwam.premium.fetcher import fetch_multi_model, ENSEMBLE_API, ENSEMBLE_API_KEY
from uwam.premium.model_metadata import PRODUCTION_MODELS
from uwam.features.geometry import compute_geometry_features
from uwam.stations.registry import StationRegistry

ROOT = Path(__file__).resolve().parents[1]
ET = ZoneInfo("America/New_York")
UTC = ZoneInfo("UTC")

now_et = datetime.now(ET)
now_utc = datetime.now(UTC)
target = date(2026, 3, 23)

print("=" * 90)
print("  FRESHNESS CHECK — Mar 23 Ensemble Data")
print("  Time: {} ET / {} UTC".format(
    now_et.strftime("%I:%M:%S %p"), now_utc.strftime("%H:%M UTC")))
print("=" * 90)

# ECMWF update schedule:
# 00z run: available ~5:30 UTC (1:30 AM ET)
# 06z run: available ~11:30 UTC (7:30 AM ET)
# 12z run: available ~17:30 UTC (1:30 PM ET)
# 18z run: available ~23:30 UTC (7:30 PM ET)
print()
print("  ECMWF update schedule (approximate availability):")
print("    00z → ~01:30 AM ET | 06z → ~07:30 AM ET")
print("    12z → ~01:30 PM ET | 18z → ~07:30 PM ET")
print()

# Fetch fresh data for our two signal cities + Austin (held)
check_cities = ["Austin", "San Antonio", "Las Vegas", "Miami"]

for city in check_cities:
    station = StationRegistry.get(city)
    if not station:
        continue

    multi = fetch_multi_model(
        city=city, lat=station.lat, lon=station.lon,
        target_date=target, timezone=station.tz,
        delay_between=1.5,
    )

    print("  {} — Mar 23:".format(city))

    # Compare with earlier archived data if available
    archive_dir = ROOT / "data" / "premium_archive" / "ecmwf_ifs025" / city.replace(" ", "_") / target.isoformat()
    earlier_mean = None
    if archive_dir.exists():
        for f in sorted(archive_dir.glob("*.json")):
            try:
                d = json.loads(f.read_text())
                earlier_mean = d.get("tmax_summary", {}).get("ens_mean")
                earlier_ts = d.get("archived_at_utc", "?")[:19]
                break
            except Exception:
                pass

    for mid, r in multi.results.items():
        if not r.success:
            print("    {:<20s} FAIL".format(mid))
            continue

        features = compute_geometry_features(
            r.member_tmax, 84.0, 88.0, "B", False)
        fi = features.frac_in if features else -1

        # For Austin B86.5 bracket
        if city == "Austin":
            features2 = compute_geometry_features(
                r.member_tmax, 84.0, 88.0, "B", False)
            fi2 = features2.frac_in if features2 else -1
            print("    {:<20s} mean={:.1f}F std={:.1f}F | B86.5 frac_in={:.3f}".format(
                mid, r.ens_mean, r.ens_std, fi2))
        elif city == "San Antonio":
            features2 = compute_geometry_features(
                r.member_tmax, 84.0, 86.0, "B", False)
            fi2 = features2.frac_in if features2 else -1
            print("    {:<20s} mean={:.1f}F std={:.1f}F | B85.5 frac_in={:.3f}".format(
                mid, r.ens_mean, r.ens_std, fi2))
        else:
            print("    {:<20s} mean={:.1f}F std={:.1f}F".format(
                mid, r.ens_mean, r.ens_std))

    # Show change from earlier
    ecmwf = multi.results.get("ecmwf_ifs025")
    if ecmwf and ecmwf.success and earlier_mean is not None:
        delta = ecmwf.ens_mean - earlier_mean
        print("    ECMWF change from archive: {:+.1f}F (was {:.1f}F, now {:.1f}F)".format(
            delta, earlier_mean, ecmwf.ens_mean))
    elif ecmwf and ecmwf.success:
        print("    No earlier archive to compare (first fetch for this date)")

    print()

print("=" * 90)
