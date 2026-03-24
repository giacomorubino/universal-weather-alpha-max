#!/usr/bin/env python3
"""Single dry-run cycle to verify AM session logic works."""
import sys
import uuid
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
from uwam.premium.fetcher import fetch_multi_model
from uwam.premium.disagreement import compute_disagreement

ROOT = Path(__file__).resolve().parents[1]
ET = ZoneInfo("America/New_York")
TARGET = date(2026, 3, 23)

CITY_EXCLUDE = {"Boston", "Phoenix"}
MIN_FRAC_IN = 0.55
STRONG_FRAC_IN = 0.70
MAX_YES_PRICE = 0.30
FIXED_NOTIONAL = 50.0
VETO_R = 2.0
VETO_SPREAD = 6.0

env = load_env(ROOT / ".env")
pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
env.update({k: v for k, v in pred_env.items() if k not in env})
client = KalshiClient.from_env(env, mode="trade")

bal = client.get_balance()
now = datetime.now(ET)
print("=" * 90)
print("  DRY RUN — SINGLE CYCLE TEST")
print("  Time: {} | Target: {} | Balance: ${:.2f}".format(
    now.strftime("%I:%M:%S %p ET"), TARGET, bal.get("balance", 0) / 100))
print("=" * 90)

# Held
resp = client.get_positions()
held = set()
for p in resp.get("market_positions", []):
    t = p.get("ticker", "")
    q = int(float(str(p.get("position_fp", "0"))))
    if q != 0:
        held.add(t)
        print("  HELD: {} qty={}".format(t, q))

# Discover
contracts = discover_contracts(client, [TARGET], cities=None,
                                min_yes_price=0.03, max_yes_price=MAX_YES_PRICE)
contracts = [c for c in contracts if c.market_type == "B"
             and c.city not in CITY_EXCLUDE
             and c.price_source == "bid_ask"]
print("\n  Discovered: {} contracts".format(len(contracts)))

# Score
import time
city_members = {}
for contract in contracts:
    city = contract.city
    if city not in city_members:
        station = StationRegistry.get(city)
        if not station:
            city_members[city] = None
            continue
        members = extract_member_tmax_v3(
            lat=station.lat, lon=station.lon,
            target_date=TARGET, timezone=station.tz, timeout=20)
        city_members[city] = members
        time.sleep(0.3)

# Multi-model for disagreement (all cities at once)
print("  Fetching multi-model for disagreement...")
city_multi = {}
for city in set(c.city for c in contracts):
    station = StationRegistry.get(city)
    if not station:
        continue
    multi = fetch_multi_model(
        city=city, lat=station.lat, lon=station.lon,
        target_date=TARGET, timezone=station.tz,
        model_ids=["ecmwf_ifs025", "gfs025", "icon_seamless", "gem_global"],
        delay_between=1.0)
    city_multi[city] = multi

# Process signals
print("\n  SIGNALS:")
print("  {:<36s} {:<14s} {:>7s} {:>5s} {:>5s} {:>5s} {:>4s} {}".format(
    "Ticker", "City", "frac_in", "YES", "NO", "R", "Sprd", "Action"))
print("  " + "-" * 95)

for contract in sorted(contracts, key=lambda c: c.ticker):
    city = contract.city
    members = city_members.get(city)
    if members is None:
        continue
    valid = members[np.isfinite(members)]
    if len(valid) < 30:
        continue

    features = compute_geometry_features(
        members, contract.threshold_low, contract.threshold_high,
        contract.market_type, contract.is_lower_tail)
    if features is None or features.frac_in < MIN_FRAC_IN:
        continue

    # Disagreement
    multi = city_multi.get(city)
    R = 0.0
    spread = 0.0
    veto = False
    if multi and multi.n_models_ok >= 2:
        d = compute_disagreement(multi, contract.ticker,
                                  contract.threshold_low, contract.threshold_high)
        R = d.R if np.isfinite(d.R) else 0.0
        spread = d.max_min_spread if np.isfinite(d.max_min_spread) else 0.0
        veto = R > VETO_R and spread > VETO_SPREAD

    no_price = 1.0 - (contract.yes_bid or contract.yes_price)
    no_ask_c = int(round(no_price * 100))

    if contract.ticker in held:
        action = "HELD"
    elif veto:
        action = "VETOED (R={:.1f} spread={:.1f}F)".format(R, spread)
    elif features.frac_in >= STRONG_FRAC_IN:
        action = "[DRY] BUY {}x NO @{}c IMMEDIATE".format(
            int(FIXED_NOTIONAL / no_price), no_ask_c)
    else:
        action = "[DRY] BUY {}x NO @{}c PASSIVE".format(
            int(FIXED_NOTIONAL / no_price), no_ask_c - 1)

    print("  {:<36s} {:<14s} {:>7.3f} ${:.2f} ${:.2f} {:>5.2f} {:>3.1f}F {}".format(
        contract.ticker, city, features.frac_in,
        contract.yes_price, no_price, R, spread, action))

print("\n  Dry run complete — pipeline working correctly")
print("=" * 90)
