#!/usr/bin/env python3
"""Exact daemon signal reproduction — follows cycle.py logic precisely.

NO manual interpretation. Just the pipeline as coded:
1. Discover B-only, YES in [3c, 30c], exclude Boston/Phoenix
2. Filter bid_ask quoted only
3. Fetch ECMWF 51-member ensemble, require >= 30 valid
4. Compute frac_in (NWS-aligned geometry)
5. Filter frac_in >= 0.55
6. Sort descending by frac_in
7. Fixed $50 notional sizing
8. Show results

High frac_in = ensemble overconfidence = good NO trade.
This is validated at 86% NO win rate over 1,194 contracts.
"""
import sys
from pathlib import Path
from datetime import date, datetime
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient
from uwam.data.market_discovery import discover_contracts
from uwam.forecasts.tmax_extractor import extract_member_tmax_v3
from uwam.features.geometry import compute_geometry_features
from uwam.stations.registry import StationRegistry
from uwam.risk.sizing import kalshi_fee

ROOT = Path(__file__).resolve().parents[1]
ET = ZoneInfo("America/New_York")

# EXACT production constants from cycle.py
CITY_EXCLUDE_WF = {"Boston", "Phoenix"}
MIN_FRAC_IN = 0.55
MAX_YES_PRICE_DISCOVERY = 0.30
MIN_YES_PRICE = 0.03
FIXED_NOTIONAL = 50.0
MIN_VALID_MEMBERS = 30

env = load_env(ROOT / ".env")
pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
env.update({k: v for k, v in pred_env.items() if k not in env})
client = KalshiClient.from_env(env, mode="trade")

now_et = datetime.now(ET)
target = date.today()  # always scan today's contracts

bal = client.get_balance()
print("=" * 100)
print("  DAEMON SIGNAL — EXACT PIPELINE REPRODUCTION")
print("  Time: {}".format(now_et.strftime("%I:%M:%S %p ET")))
print("  Target: {}".format(target))
print("  Balance: ${:.2f}".format(bal.get("balance", 0) / 100))
print("  Logic: high frac_in = ensemble overconfidence = good NO trade")
print("  Backtest: 86% NO win rate at frac_in >= 0.55, YES < 30c")
print("=" * 100)

# Step 1: Get held positions for dedup
resp = client.get_positions()
held_set = set()
for p in resp.get("market_positions", []):
    ticker = p.get("ticker", "")
    qty = int(float(str(p.get("position_fp", "0"))))
    if qty != 0:
        held_set.add(ticker)
        print("  HELD: {} qty={}".format(ticker, qty))

# Step 2: Discover contracts (exact cycle.py logic)
contracts = discover_contracts(
    client, [target], cities=None,
    min_yes_price=MIN_YES_PRICE,
    max_yes_price=MAX_YES_PRICE_DISCOVERY,
)
contracts = [c for c in contracts if c.market_type == "B"]
contracts = [c for c in contracts if c.city not in CITY_EXCLUDE_WF]
contracts = [c for c in contracts if c.price_source == "bid_ask"]
print("\n  Step 1-2: {} B contracts, bid_ask, YES in [3c,30c], excl Boston/Phoenix".format(
    len(contracts)))

# Step 3-4: Fetch ensemble + compute frac_in
import time
city_members = {}
scored = []

for contract in contracts:
    city = contract.city

    # Fetch ensemble once per city
    if city not in city_members:
        station = StationRegistry.get(city)
        if station is None:
            city_members[city] = np.array([])
            continue
        members = extract_member_tmax_v3(
            lat=station.lat, lon=station.lon,
            target_date=target, timezone=station.tz,
            timeout=20,
        )
        if members is not None:
            valid_n = int(np.sum(np.isfinite(members)))
            if valid_n >= MIN_VALID_MEMBERS:
                city_members[city] = members
            else:
                city_members[city] = np.array([])
        else:
            city_members[city] = np.array([])
        time.sleep(0.5)

    members = city_members.get(city, np.array([]))
    valid_members = members[np.isfinite(members)] if len(members) > 0 else members
    if len(valid_members) < MIN_VALID_MEMBERS:
        continue

    features = compute_geometry_features(
        members, contract.threshold_low, contract.threshold_high,
        contract.market_type, contract.is_lower_tail,
    )
    if features is None:
        continue

    scored.append((features, contract))

print("  Step 3-4: {} contracts scored with ensemble geometry".format(len(scored)))

# Step 5: Filter frac_in >= 0.55
qualifying = [(f, c) for f, c in scored if f.frac_in >= MIN_FRAC_IN]
print("  Step 5: {} pass frac_in >= {}".format(len(qualifying), MIN_FRAC_IN))

# Step 6: Sort by frac_in descending
qualifying.sort(key=lambda x: x[0].frac_in, reverse=True)

# Step 7: Dedup
new_signals = [(f, c) for f, c in qualifying if c.ticker not in held_set]
print("  Step 6-7: {} after dedup (held={})".format(
    len(new_signals), len(qualifying) - len(new_signals)))

# Display ALL scored contracts (full universe)
print()
print("  FULL SCORED UNIVERSE (all {} contracts):".format(len(scored)))
print("  {:>3s} {:<36s} {:<14s} {:>7s} {:>6s} {:>5s} {:>5s} {:>5s} {:>5s} {}".format(
    "#", "Ticker", "City", "frac_in", "EnsMn", "Std", "Above", "Below", "YES", ""))
print("  " + "-" * 105)

scored.sort(key=lambda x: x[0].frac_in, reverse=True)
for i, (f, c) in enumerate(scored):
    passes = f.frac_in >= MIN_FRAC_IN
    held = c.ticker in held_set
    marker = ""
    if passes and held:
        marker = "HELD"
    elif passes and not held:
        marker = ">>> SIGNAL"
    print("  {:>3d} {:<36s} {:<14s} {:>7.3f} {:>5.1f}F {:>5.1f} {:>5.3f} {:>5.3f} ${:.2f} {}".format(
        i + 1, c.ticker, c.city, f.frac_in,
        f.ens_mean, f.ens_std, f.frac_above, f.frac_below,
        c.yes_price, marker))

# Display qualifying signals with sizing
if qualifying:
    print()
    print("  QUALIFYING SIGNALS (frac_in >= 0.55):")
    print("  " + "-" * 90)
    for f, c in qualifying:
        held = c.ticker in held_set
        no_price = 1.0 - (c.yes_bid or c.yes_price)
        n = int(FIXED_NOTIONAL / no_price) if no_price > 0.01 else 0
        cost = n * no_price
        fee = kalshi_fee(n, int(round(c.yes_price * 100)), 0.07)

        print("  {} {} | frac_in={:.3f} | mean={:.1f}F std={:.1f}F".format(
            c.ticker, c.city, f.frac_in, f.ens_mean, f.ens_std))
        print("    {}x NO @${:.2f} = ${:.2f} + ${:.2f} fee | YES=${:.2f} | {}".format(
            n, no_price, cost, fee, c.yes_price,
            "HELD" if held else "NEW"))

if not new_signals:
    print("\n  No new signals (all qualifying are already held or none qualify)")

print()
print("=" * 100)
