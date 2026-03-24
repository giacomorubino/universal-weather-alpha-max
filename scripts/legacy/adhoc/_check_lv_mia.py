#!/usr/bin/env python3
"""Detailed multi-model disagreement check for Las Vegas B96.5 and Miami B79.5."""
import sys
from pathlib import Path
from datetime import date
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient
from uwam.premium.fetcher import fetch_multi_model
from uwam.premium.disagreement import compute_disagreement, should_veto_trade, compute_size_haircut
from uwam.features.geometry import compute_geometry_features
from uwam.stations.registry import StationRegistry

ROOT = Path(__file__).resolve().parents[1]
env = load_env(ROOT / ".env")
pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
env.update({k: v for k, v in pred_env.items() if k not in env})
client = KalshiClient.from_env(env, mode="read")

target = date(2026, 3, 23)

checks = [
    ("Las Vegas", "KXHIGHTLV-26MAR23-B96.5", 96.0, 97.0),
    ("Miami", "KXHIGHMIA-26MAR23-B79.5", 79.0, 80.0),
]

for city, ticker, lo, hi in checks:
    station = StationRegistry.get(city)
    nws_lo = lo - 0.5
    nws_hi = hi + 0.5

    mkt = client.get_market(ticker)
    yb = mkt.get("yes_bid_dollars", "?")
    ya = mkt.get("yes_ask_dollars", "?")

    print("=" * 90)
    print("  {} — {}".format(ticker, city))
    print("  Bracket [{:.0f},{:.0f})F → NWS [{:.1f},{:.1f})F".format(lo, hi, nws_lo, nws_hi))
    print("  Market: YES b={} a={}".format(yb, ya))
    print("=" * 90)

    multi = fetch_multi_model(
        city=city, lat=station.lat, lon=station.lon,
        target_date=target, timezone=station.tz,
        delay_between=1.5,
    )

    print("\n  PER-MODEL DETAIL:")
    print("  {:<20s} {:>6s} {:>5s} {:>7s} {:>6s} {:>6s} {:>20s}".format(
        "Model", "Mean", "Std", "frac_in", "Above", "Below", "Member range"))
    print("  " + "-" * 75)

    for mid, r in multi.results.items():
        if not r.success:
            print("  {:<20s} FAIL".format(mid))
            continue

        features = compute_geometry_features(r.member_tmax, lo, hi, "B", False)
        if not features:
            print("  {:<20s} cannot compute".format(mid))
            continue

        valid = r.member_tmax[np.isfinite(r.member_tmax)]
        n_in = int(np.sum((valid >= nws_lo) & (valid < nws_hi)))

        print("  {:<20s} {:>5.1f}F {:>5.1f} {:>7.3f} {:>6.3f} {:>6.3f} [{:.1f} — {:.1f}]F".format(
            mid, features.ens_mean, features.ens_std,
            features.frac_in, features.frac_above, features.frac_below,
            np.min(valid), np.max(valid)))
        print("  {:20s} {}/{} members in bracket".format("", n_in, len(valid)))

    # Disagreement
    disagree = compute_disagreement(multi, ticker, lo, hi)
    veto, reason = should_veto_trade(disagree)
    _, haircut, haircut_reason = compute_size_haircut(disagree, 50)

    print("\n  DISAGREEMENT METRICS:")
    print("    Consensus mean:   {:.1f}F".format(disagree.mu_bar))
    print("    Model spread:     {:.1f}F (max-min of means)".format(disagree.max_min_spread))
    print("    R ratio:          {:.2f} (D/sqrt(W))".format(disagree.R))
    print("    W (within):       {:.2f}".format(disagree.W))
    print("    D² (between):     {:.2f}".format(disagree.D_sq))
    print("    frac_in range:    [{:.3f}, {:.3f}]".format(
        disagree.frac_in_min, disagree.frac_in_max))
    print("    frac_in std:      {:.3f}".format(disagree.frac_in_std))
    print("    frac_in consensus:{:.3f}".format(disagree.frac_in_consensus))

    print("\n  GATES:")
    print("    Mean gate (>4F):  {} (spread={:.1f}F)".format(
        disagree.mean_gate_triggered, disagree.max_min_spread))
    print("    R gate (>1.5):    {} (R={:.2f})".format(
        disagree.R_gate_triggered, disagree.R))
    print("    frac_in gate:     {} (std={:.3f})".format(
        disagree.frac_in_gate_triggered, disagree.frac_in_std))

    print("\n  VERDICT:")
    print("    Veto:    {} — {}".format(veto, reason))
    print("    Haircut: {:.0f}% — {}".format(haircut * 100, haircut_reason))
    print()
