#!/usr/bin/env python3
"""Verify ensemble data alignment between trade time and now."""
import sys
from pathlib import Path
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import httpx

from uwam.features.tmax_interpolation import quadratic_interp_peak
from uwam.features.geometry import compute_geometry_features
from uwam.forecasts.tmax_extractor import extract_member_tmax_v3
from uwam.stations.registry import StationRegistry

TARGET = date(2026, 3, 21)

# Our 5 positions with trade-time frac_in values
POSITIONS = [
    ("KXHIGHDEN-26MAR21-B86.5", "Denver", 86, 87, 0.760),
    ("KXHIGHMIA-26MAR21-B77.5", "Miami", 77, 78, 0.680),
    ("KXHIGHTSEA-26MAR21-B48.5", "Seattle", 48, 49, 0.680),
    ("KXHIGHTOKC-26MAR21-B93.5", "Oklahoma City", 93, 94, 0.640),
    ("KXHIGHTDAL-26MAR21-B90.5", "Dallas", 90, 91, 0.620),
]

now_et = datetime.now(ZoneInfo("America/New_York"))
print(f"Time: {now_et.strftime('%H:%M:%S ET on %b %d')}")
print(f"Target date: {TARGET}")
print(f"Trade time: ~7:28 PM ET on Mar 20 (12z ECMWF PM window)")
print(f"Current ensemble: latest available (likely 12z Mar 21 or 00z Mar 21)")
print()

print("=" * 100)
print("  DATA ALIGNMENT CHECK: Trade-time vs Current Ensemble")
print("=" * 100)
print()
print(f"  {'Ticker':<34s} {'City':<15s} {'Bracket':>8s} "
      f"{'Trade frac':>10s} {'Now frac':>8s} {'Delta':>7s} {'Status':<12s}")
print(f"  {'-' * 98}")

for ticker, city, lo, hi, trade_frac in POSITIONS:
    station = StationRegistry.get(city)
    if station is None:
        print(f"  {ticker:<34s} {city:<15s} STATION NOT FOUND")
        continue

    members = extract_member_tmax_v3(
        lat=station.lat, lon=station.lon,
        target_date=TARGET, timezone=station.tz, timeout=20)

    if members is None:
        print(f"  {ticker:<34s} {city:<15s} ENSEMBLE FETCH FAILED")
        continue

    feat = compute_geometry_features(members, lo, hi, "B", False)
    if feat is None:
        print(f"  {ticker:<34s} {city:<15s} GEOMETRY FAILED")
        continue

    now_frac = feat.frac_in
    delta = now_frac - trade_frac

    if abs(delta) < 0.02:
        status = "ALIGNED"
    elif abs(delta) < 0.10:
        status = "SHIFTED"
    else:
        status = "DIVERGED!"

    bracket = f"{lo}-{hi}"
    print(f"  {ticker:<34s} {city:<15s} {bracket:>8s} "
          f"{trade_frac:>10.3f} {now_frac:>8.3f} {delta:>+7.3f} {status:<12s}")

    # Show ensemble detail
    valid = members[np.isfinite(members)]
    nws_lo = lo - 0.5
    nws_hi = hi + 0.5
    n_in = int(np.sum((valid >= nws_lo) & (valid < nws_hi)))
    print(f"  {'':>34s} {'':>15s} {'':>8s} "
          f"  ens: mean={feat.ens_mean:.1f}F std={feat.ens_std:.1f}F "
          f"range=[{np.min(valid):.1f},{np.max(valid):.1f}]F "
          f"members={n_in}/{len(valid)} in [{nws_lo:.1f},{nws_hi:.1f})")

print()
print("  INTERPRETATION:")
print("    ALIGNED  = ensemble hasn't changed meaningfully (same ECMWF run)")
print("    SHIFTED  = newer model run has slightly different forecast")
print("    DIVERGED = newer model run disagrees significantly — signal may be invalid")
print()
print("  NOTE: Open-Meteo returns the LATEST available ECMWF run.")
print("  At trade time (~7:28 PM ET Mar 20): 12z Mar 20 run")
print("  Now (~8 PM ET Mar 21): likely 12z Mar 21 run (a full 24h newer)")
print("  Some divergence is EXPECTED since the newer run has more recent obs.")
