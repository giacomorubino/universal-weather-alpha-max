#!/usr/bin/env python3
"""Check all Philadelphia contracts for Mar 17."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from datetime import date
from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient
from uwam.data.market_discovery import discover_contracts
from uwam.forecasts.tmax_extractor import extract_member_tmax_v3
from uwam.features.geometry import compute_geometry_features
from uwam.stations.registry import StationRegistry

ROOT = Path(__file__).resolve().parents[1]
env = load_env(ROOT / ".env")
pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
env.update({k: v for k, v in pred_env.items() if k not in env})
client = KalshiClient.from_env(env, mode="read")

target = date(2026, 3, 17)

# Get all Philly contracts (wide price filter)
contracts = discover_contracts(client, [target], cities=["Philadelphia"],
                               min_yes_price=0.01, max_yes_price=0.99)

# Get ensemble
station = StationRegistry.get("Philadelphia")
members = extract_member_tmax_v3(lat=station.lat, lon=station.lon,
                                 target_date=target, timezone=station.tz)
valid = members[np.isfinite(members)]

p10, p50, p90 = np.percentile(valid, [10, 50, 90])
print(f"Philadelphia ensemble for Mar 17:")
print(f"  mean={np.mean(valid):.1f}F  std={np.std(valid):.1f}F  n={len(valid)}")
print(f"  P10={p10:.0f}  P50={p50:.0f}  P90={p90:.0f}")
print(f"  min={np.min(valid):.1f}  max={np.max(valid):.1f}")
print()

b_contracts = [c for c in contracts if c.market_type == "B"]
t_contracts = [c for c in contracts if c.market_type == "T"]

print(f"Brackets: {len(b_contracts)}  Tails: {len(t_contracts)}")
print()

print(f"{'Ticker':<36s} {'Bracket':>10s} {'frac_in':>7s} {'YES':>5s} {'NO':>5s} {'Sprd':>4s} {'Vol':>5s} {'Note':<15s}")
print("-" * 95)

for c in sorted(b_contracts, key=lambda x: x.midpoint):
    feat = compute_geometry_features(members, c.threshold_low, c.threshold_high, c.market_type, False)
    fi = feat.frac_in if feat else 0
    spread_str = f"{c.spread_cents}c" if c.spread_cents is not None else "-"

    # Would it make the top 10?
    note = ""
    if fi >= 0.12:
        note = "<-- SIGNAL"
    elif fi > 0:
        note = f"(rank ~{int(1/fi) if fi > 0 else 99})"

    print(f"{c.ticker:<36s} [{c.threshold_low:.0f}-{c.threshold_high:.0f}]    "
          f"{fi:>7.3f} ${c.yes_price:.2f} ${c.no_price:.2f} {spread_str:>4s} {c.volume:>5d}  {note}")

# Explain why none made top 10
print()
print("Why Philly didn't make the top 10:")
print(f"  Ensemble std = {np.std(valid):.1f}F (wide spread)")
print(f"  With std={np.std(valid):.1f}, members are spread across many brackets")
print(f"  -> low frac_in for any single bracket")
print(f"  Compare to Phoenix (std=0.6F) where members concentrate in 1-2 brackets")
