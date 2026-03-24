#!/usr/bin/env python3
"""Position health check + dry run daemon signal for Mar 22.

1. Fetch fresh ECMWF ensemble for all cities
2. Check all existing Mar 22 positions against frac_in >= 0.55
3. Run full daemon signal scan (dry run) to find new opportunities
"""
import sys
import json
from pathlib import Path
from datetime import date, datetime
from zoneinfo import ZoneInfo
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient
from uwam.data.market_discovery import discover_contracts, parse_ticker
from uwam.forecasts.tmax_extractor import extract_member_tmax_v3
from uwam.features.geometry import compute_geometry_features
from uwam.signals.scorer import FracInScorer
from uwam.stations.registry import StationRegistry
from uwam.risk.sizing import kalshi_fee

ROOT = Path(__file__).resolve().parents[1]
TARGET = date(2026, 3, 22)
ET = ZoneInfo("America/New_York")

# Production constants (from cycle.py)
CITY_EXCLUDE_WF = {"Boston", "Phoenix"}
MIN_VALID_MEMBERS = 30
MIN_FRAC_IN = 0.55
MAX_YES_PRICE = 0.30
MIN_YES_PRICE = 0.03
FIXED_NOTIONAL = 50.0

now_et = datetime.now(ET)
print("=" * 80)
print("  UWAM — Position Health Check + Signal Scan")
print("  Time: {}".format(now_et.strftime("%I:%M:%S %p ET")))
print("  Target: {}".format(TARGET))
print("=" * 80)

# Connect
env = load_env(ROOT / ".env")
pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
env.update({k: v for k, v in pred_env.items() if k not in env})
client = KalshiClient.from_env(env, mode="trade")

bal = client.get_balance()
balance = bal.get("balance", 0) / 100.0
print("\n  Balance: ${:.2f}".format(balance))

# ── Get existing positions ──
resp = client.get_positions()
positions = {}
for p in resp.get("market_positions", []):
    ticker = p.get("ticker", "")
    qty = int(float(str(p.get("position_fp", p.get("position", "0")))))
    if qty != 0:
        parsed = parse_ticker(ticker)
        if parsed and parsed["event_date"] == TARGET:
            positions[ticker] = {"qty": qty, "abs_qty": abs(qty), "parsed": parsed}

print("  Mar 22 positions: {}".format(len(positions)))
if not positions:
    print("  WARNING: No Mar 22 positions found!")
for t, info in positions.items():
    print("    {}: qty={}".format(t, info["qty"]))

# ── Fetch fresh ensemble (with delays to avoid rate limits) ──
print("\n  Fetching fresh ECMWF ensemble (with rate limit protection)...")
ensembles = {}
for city in StationRegistry.all_cities():
    if city in CITY_EXCLUDE_WF:
        continue
    station = StationRegistry.get(city)
    if station is None:
        continue
    try:
        members = extract_member_tmax_v3(
            lat=station.lat, lon=station.lon,
            target_date=TARGET, timezone=station.tz,
            timeout=20,
        )
        if members is not None:
            valid_n = int(np.sum(np.isfinite(members)))
            if valid_n >= MIN_VALID_MEMBERS:
                ensembles[city] = members
                print("    {:<18s} {} members, mean={:.1f}F, std={:.1f}F".format(
                    city, valid_n, np.nanmean(members), np.nanstd(members)))
            else:
                print("    {:<18s} FAIL: only {} valid members".format(city, valid_n))
        else:
            print("    {:<18s} FAIL: no data".format(city))
    except Exception as e:
        print("    {:<18s} FAIL: {}".format(city, e))
    time.sleep(0.3)  # rate limit protection

print("\n  Ensemble loaded for {}/{} cities".format(
    len(ensembles), len(StationRegistry.all_cities()) - len(CITY_EXCLUDE_WF)))

# ══════════════════════════════════════════════════════════════════
#  PART 1: POSITION HEALTH CHECK
# ══════════════════════════════════════════════════════════════════
print("\n" + "=" * 80)
print("  POSITION HEALTH CHECK — frac_in threshold: {}".format(MIN_FRAC_IN))
print("=" * 80)

series_map = StationRegistry.series_to_city()
all_healthy = True

for ticker, pos_info in positions.items():
    parsed = pos_info["parsed"]
    city = series_map.get(parsed["series"], "???")
    members = ensembles.get(city)
    abs_qty = pos_info["abs_qty"]

    if members is None:
        print("  !! {:<32s} {:<14s} — NO ENSEMBLE DATA, CANNOT CHECK".format(ticker, city))
        all_healthy = False
        continue

    valid = members[np.isfinite(members)]
    features = compute_geometry_features(
        members, parsed["threshold_low"], parsed["threshold_high"],
        parsed["market_type"], False,
    )
    if features is None:
        print("  !! {:<32s} {:<14s} — CANNOT COMPUTE features".format(ticker, city))
        all_healthy = False
        continue

    frac_in = features.frac_in
    status = "HEALTHY" if frac_in >= MIN_FRAC_IN else "DETERIORATED"
    marker = "OK" if frac_in >= MIN_FRAC_IN else "EXIT NEEDED"

    # Get current market price
    try:
        mkt = client.get_market(ticker)
        yes_bid = mkt.get("yes_bid_dollars", "?")
        yes_ask = mkt.get("yes_ask_dollars", "?")
        price_info = "YES bid={} ask={}".format(yes_bid, yes_ask)
    except Exception:
        price_info = "price unavailable"

    print("  {} {:<32s} {:<14s} frac_in={:.3f} qty={} — {} [{}]".format(
        "OK" if frac_in >= MIN_FRAC_IN else "!!",
        ticker, city, frac_in, abs_qty, marker, price_info))

    # Ensemble detail
    nws_lo = parsed["threshold_low"] - 0.5
    nws_hi = parsed["threshold_high"] + 0.5
    n_in = int(np.sum((valid >= nws_lo) & (valid < nws_hi)))
    print("       Ensemble: mean={:.1f}F std={:.1f}F | {}/{} in [{:.1f}, {:.1f})F".format(
        features.ens_mean, features.ens_std, n_in, len(valid), nws_lo, nws_hi))

if all_healthy:
    print("\n  All positions HEALTHY — no exits needed")
else:
    print("\n  WARNING: Some positions could not be checked or have degraded")

print("=" * 80)

# ══════════════════════════════════════════════════════════════════
#  PART 2: DRY RUN DAEMON SIGNAL SCAN
# ══════════════════════════════════════════════════════════════════
print("\n" + "=" * 80)
print("  DAEMON SIGNAL SCAN (DRY RUN)")
print("  Production filters: B-only, YES<30c, excl Boston/Phoenix, frac_in>=0.55")
print("=" * 80)

# Discover contracts
contracts = discover_contracts(
    client, [TARGET], cities=None,
    min_yes_price=MIN_YES_PRICE,
    max_yes_price=MAX_YES_PRICE,
)
contracts = [c for c in contracts if c.market_type == "B"]
contracts = [c for c in contracts if c.city not in CITY_EXCLUDE_WF]
contracts = [c for c in contracts if c.price_source == "bid_ask"]

print("\n  Discovered {} B contracts (bid_ask, YES<30c, excl Boston/Phoenix)".format(len(contracts)))

# Score all
scorer = FracInScorer()
all_scored = []
qualifying = []

for contract in contracts:
    city = contract.city
    members = ensembles.get(city)
    if members is None:
        continue

    valid = members[np.isfinite(members)]
    if len(valid) < MIN_VALID_MEMBERS:
        continue

    features = compute_geometry_features(
        members, contract.threshold_low, contract.threshold_high,
        contract.market_type, contract.is_lower_tail,
    )
    if features is None:
        continue

    candidate = scorer.score_candidate(
        contract_id=contract.ticker, city=city,
        event_date=TARGET.isoformat(), market_type=contract.market_type,
        yes_price=contract.yes_price,
        threshold_low=contract.threshold_low,
        threshold_high=contract.threshold_high,
        is_lower_tail=contract.is_lower_tail,
        features=features,
    )
    all_scored.append((candidate, contract))
    if features.frac_in >= MIN_FRAC_IN:
        qualifying.append((candidate, contract))

all_scored.sort(key=lambda x: x[0].score, reverse=True)
qualifying.sort(key=lambda x: x[0].score, reverse=True)

held_set = set(positions.keys())
new_signals = [(c, con) for c, con in qualifying if c.contract_id not in held_set]

print("  Total scored: {}".format(len(all_scored)))
print("  Pass frac_in >= 0.55: {}".format(len(qualifying)))
print("  Already held (dedup): {}".format(len(qualifying) - len(new_signals)))
print("  NEW actionable signals: {}".format(len(new_signals)))

# Show top signals
n_show = min(15, len(all_scored))
print("\n  Top {} by frac_in:".format(n_show))
print("  {:>3s} {:<34s} {:<14s} {:>7s} {:>5s} {:>5s} {:>4s} {:>5s} {}".format(
    "#", "Ticker", "City", "frac_in", "YES", "NO", "Sprd", "Vol", "Status"))
print("  " + "-" * 95)

for i, (c, con) in enumerate(all_scored[:n_show]):
    spread_str = "{}c".format(con.spread_cents) if con.spread_cents is not None else "-"
    held = "HELD" if c.contract_id in held_set else ""
    qual = "NEW" if c.score >= MIN_FRAC_IN and c.contract_id not in held_set else ""
    marker = held or qual
    print("  {:>3d} {:<34s} {:<14s} {:>7.3f} ${:.2f} ${:.2f} {:>4s} {:>5d} {}".format(
        i+1, c.contract_id, c.city, c.score,
        c.yes_price, c.no_price, spread_str, con.volume, marker))

# Detail on new actionable signals
if new_signals:
    print("\n  NEW ACTIONABLE SIGNALS (would trade):")
    total_cost = 0
    for c, con in new_signals:
        no_price = c.no_price
        n = int(min(FIXED_NOTIONAL, 200.0) / no_price) if no_price > 0.01 else 0
        cost = n * no_price
        fee = kalshi_fee(n, int(round(c.yes_price * 100)), 0.07)
        total_cost += cost + fee
        city = c.city
        members = ensembles.get(city, np.array([]))
        valid = members[np.isfinite(members)] if len(members) > 0 else members

        print("    {:<34s} {:<14s} frac_in={:.3f}".format(c.contract_id, c.city, c.score))
        print("      {}x NO @${:.2f} = ${:.2f} + ${:.2f} fee".format(n, no_price, cost, fee))
        if len(valid) > 0:
            print("      Ensemble: mean={:.1f}F std={:.1f}F range=[{:.1f}, {:.1f}]F".format(
                np.mean(valid), np.std(valid), np.min(valid), np.max(valid)))

    print("\n    Total outlay if all executed: ${:.2f}".format(total_cost))
    print("    Balance after: ${:.2f}".format(balance - total_cost))
else:
    print("\n  No new signals above threshold")

print("\n" + "=" * 80)
