#!/usr/bin/env python3
"""Disagreement check for 3 new Mar 24 signals."""
import sys
from pathlib import Path
from datetime import date
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient
from uwam.premium.fetcher import fetch_multi_model
from uwam.premium.disagreement import compute_disagreement
from uwam.features.geometry import compute_geometry_features
from uwam.stations.registry import StationRegistry

ROOT = Path(__file__).resolve().parents[1]
env = load_env(ROOT / ".env")
pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
env.update({k: v for k, v in pred_env.items() if k not in env})
client = KalshiClient.from_env(env, mode="read")

target = date(2026, 3, 24)

signals = [
    ("KXHIGHTSFO-26MAR24-B73.5", "San Francisco", 73.0, 74.0, 0.620),
    ("KXHIGHTATL-26MAR24-B64.5", "Atlanta", 64.0, 65.0, 0.580),
    ("KXHIGHAUS-26MAR24-B85.5", "Austin", 85.0, 86.0, 0.560),
]

print("MAR 24 NEW SIGNALS — DISAGREEMENT CHECK")
print("ECMWF-biased veto: R>2.0 AND spread>6.0F")
print("=" * 90)

for ticker, city, lo, hi, ecmwf_fi in signals:
    station = StationRegistry.get(city)
    multi = fetch_multi_model(
        city=city, lat=station.lat, lon=station.lon,
        target_date=target, timezone=station.tz, delay_between=1.5)

    print("\n  {} ({}) — ECMWF frac_in={:.3f}".format(ticker, city, ecmwf_fi))
    print("  " + "-" * 75)

    for mid, r in multi.results.items():
        if not r.success:
            print("    {:<20s} FAIL".format(mid))
            continue
        features = compute_geometry_features(r.member_tmax, lo, hi, "B", False)
        fi = features.frac_in if features else -1
        print("    {:<20s} mean={:.1f}F std={:.1f}F frac_in={:.3f} n={}".format(
            mid, r.ens_mean, r.ens_std, fi, len(r.member_tmax[np.isfinite(r.member_tmax)])))

    disagree = compute_disagreement(multi, ticker, lo, hi)
    R = disagree.R if np.isfinite(disagree.R) else 0
    spread = disagree.max_min_spread if np.isfinite(disagree.max_min_spread) else 0
    veto = R > 2.0 and spread > 6.0

    print("    Consensus: mu={:.1f}F | R={:.2f} | spread={:.1f}F | fi_consns={:.3f}".format(
        disagree.mu_bar, R, spread, disagree.frac_in_consensus))

    if veto:
        print("    >>> VETOED")
    elif R > 1.0 or spread > 4.0:
        print("    >>> CAUTION — allowed under ECMWF bias")
    else:
        print("    >>> CLEAR")

print("\n" + "=" * 90)
