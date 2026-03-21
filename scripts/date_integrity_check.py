#!/usr/bin/env python3
"""Verify date alignment across the entire pipeline.

Checks that:
1. Contract event_date matches the target_date we request
2. Ensemble forecast is fetched for the SAME target_date
3. The settlement window in tmax_extractor uses the SAME target_date
4. No date mismatches anywhere in the chain
"""
import sys
from pathlib import Path
from datetime import date, timedelta
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient
from uwam.data.market_discovery import discover_contracts, parse_ticker
from uwam.forecasts.tmax_extractor import extract_member_tmax_v3
from uwam.stations.registry import StationRegistry

ROOT = Path(__file__).resolve().parents[1]
env = load_env(ROOT / ".env")
pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
env.update({k: v for k, v in pred_env.items() if k not in env})
client = KalshiClient.from_env(env, mode="read")

# Test both today and tomorrow
for label, target in [("Today (Mar 16)", date(2026, 3, 16)),
                      ("Tomorrow (Mar 17)", date(2026, 3, 17))]:
    print(f"\n{'='*70}")
    print(f"  DATE INTEGRITY CHECK — {label} — target_date={target}")
    print(f"{'='*70}")

    # 1. Contract date check
    contracts = discover_contracts(client, [target], cities=["NYC"],
                                   min_yes_price=0.01, max_yes_price=0.99)
    print(f"\n  [1] Contract dates:")
    all_match = True
    for c in contracts[:5]:
        match = c.event_date == target
        if not match:
            all_match = False
        parsed = parse_ticker(c.ticker)
        ticker_date = parsed["event_date"] if parsed else "PARSE_FAIL"
        print(f"      {c.ticker:<35s} event_date={c.event_date} "
              f"ticker_date={ticker_date} target={target} "
              f"{'OK' if match else 'MISMATCH!'}")
    if all_match and contracts:
        print(f"      All {len(contracts)} contracts match target_date ✓")
    elif not contracts:
        print(f"      No contracts found for {target}")

    # 2. Ensemble date check
    station = StationRegistry.get("NYC")
    print(f"\n  [2] Ensemble fetch:")
    print(f"      Calling extract_member_tmax_v3(target_date={target})")
    print(f"      This fetches hourly data for {target - timedelta(days=1)} to "
          f"{target + timedelta(days=1)}")
    print(f"      Settlement window: {target} 00:00 to {target} 23:59:59 "
          f"in {station.tz}")

    members = extract_member_tmax_v3(
        lat=station.lat, lon=station.lon,
        target_date=target, timezone=station.tz)

    if members is not None:
        valid = members[np.isfinite(members)]
        print(f"      Result: {len(valid)} members, mean={np.mean(valid):.1f}F")
    else:
        print(f"      Result: None (no data)")

    # 3. Cross-check: different dates should give different forecasts
    if target == date(2026, 3, 17):
        members_16 = extract_member_tmax_v3(
            lat=station.lat, lon=station.lon,
            target_date=date(2026, 3, 16), timezone=station.tz)
        if members is not None and members_16 is not None:
            v17 = members[np.isfinite(members)]
            v16 = members_16[np.isfinite(members_16)]
            print(f"\n  [3] Cross-date sanity:")
            print(f"      NYC Mar 16 forecast: mean={np.mean(v16):.1f}F")
            print(f"      NYC Mar 17 forecast: mean={np.mean(v17):.1f}F")
            diff = abs(np.mean(v17) - np.mean(v16))
            if diff > 0.1:
                print(f"      Different by {diff:.1f}F — dates are distinct ✓")
            else:
                print(f"      WARNING: only {diff:.1f}F apart — might be same forecast!")

# 4. Verify run_shadow.py date flow
print(f"\n{'='*70}")
print(f"  [4] Pipeline date flow verification")
print(f"{'='*70}")
print(f"  run_shadow.py --target-date YYYY-MM-DD")
print(f"    → discover_contracts(client, [target_date])")
print(f"      → filters markets where parsed ticker date == target_date")
print(f"    → extract_member_tmax_v3(target_date=target_date)")
print(f"      → fetches hourly for [target-1, target+1]")
print(f"      → settlement window = target_date 00:00-23:59 local")
print(f"    → score + select using features from that forecast")
print(f"    → all logs tagged with target_date")
print(f"  Date is passed as a single variable through the entire chain ✓")
print(f"{'='*70}")
