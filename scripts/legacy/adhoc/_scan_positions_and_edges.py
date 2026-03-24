#!/usr/bin/env python3
"""Scan current positions against live signals + find new strong edges.

READ-ONLY — no orders placed. Shows:
  1. Current positions with live frac_in and market prices
  2. Top new opportunities by frac_in for today's contracts
  3. Position health: flag any held position where frac_in < threshold
"""
import sys
import json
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
TARGET = date.today()
MIN_FRAC_IN = 0.55  # daemon threshold
now_et = datetime.now(ZoneInfo("America/New_York"))
print(f"Time: {now_et.strftime('%H:%M:%S ET')}  Target: {TARGET}")
print()

# ── Connect ──
env = load_env(ROOT / ".env")
pred_env = Path("/mnt/c/Users/giaco/projects/predmarket/.env")
if pred_env.exists():
    env.update({k: v for k, v in load_env(pred_env).items() if k not in env})
client = KalshiClient.from_env(env, mode="trade")

bal = client.get_balance()
balance_dollars = bal.get("balance", 0) / 100.0
print(f"Balance: ${balance_dollars:.2f}")
print()

# ── 1. Get current positions ──
print("=" * 120)
print("  CURRENT POSITIONS")
print("=" * 120)

positions = client.get_positions()
held = {}
for p in positions.get("market_positions", []):
    pos_fp = p.get("position_fp", "0")
    pos = float(pos_fp) if pos_fp else 0
    if pos != 0:
        ticker = p.get("ticker", "")
        exposure = float(p.get("market_exposure_dollars", "0"))
        fees = float(p.get("fees_paid_dollars", "0"))
        held[ticker] = {
            "pos": pos,
            "qty": abs(int(pos)),
            "side": "NO" if pos < 0 else "YES",
            "exposure": exposure,
            "fees": fees,
        }

if not held:
    print("  No open positions")
else:
    print(f"  {len(held)} open positions:")
    for ticker, info in sorted(held.items()):
        print(f"    {ticker}: {info['qty']}x {info['side']} exposure=${info['exposure']:.2f} fees=${info['fees']:.2f}")
print()

# ── 2. Discover and score all contracts ──
print("=" * 120)
print("  SCANNING ALL CONTRACTS")
print("=" * 120)

contracts = discover_contracts(client, [TARGET], min_yes_price=0.01, max_yes_price=0.40)
contracts = [c for c in contracts if c.market_type == "B" and c.price_source == "bid_ask"]
print(f"  Found {len(contracts)} B contracts with bid_ask quotes")

city_members = {}
all_scored = []
failed_cities = []

for contract in contracts:
    city = contract.city
    if city not in city_members:
        station = StationRegistry.get(city)
        if station is None:
            city_members[city] = np.array([])
            continue
        members = extract_member_tmax_v3(
            lat=station.lat, lon=station.lon,
            target_date=TARGET, timezone=station.tz, timeout=20)
        if members is None:
            city_members[city] = np.array([])
            failed_cities.append(city)
            continue
        city_members[city] = members

    members = city_members.get(city, np.array([]))
    valid = members[np.isfinite(members)] if len(members) > 0 else members
    if len(valid) < 30:
        continue

    feat = compute_geometry_features(
        members, contract.threshold_low, contract.threshold_high,
        contract.market_type, contract.is_lower_tail)
    if feat is None:
        continue

    yes_bid = contract.yes_bid
    no_ask_f = (1.0 - yes_bid) if yes_bid is not None else contract.no_price

    all_scored.append({
        "ticker": contract.ticker,
        "city": city,
        "frac_in": feat.frac_in,
        "ens_mean": feat.ens_mean,
        "ens_std": feat.ens_std,
        "bracket_lo": contract.threshold_low,
        "bracket_hi": contract.threshold_high,
        "yes_price": contract.yes_price,
        "yes_bid": contract.yes_bid,
        "no_ask": no_ask_f,
        "spread": contract.spread_cents,
        "volume": contract.volume,
        "n_members": feat.n_members,
        "frac_above": feat.frac_above,
        "frac_below": feat.frac_below,
    })

all_scored.sort(key=lambda x: x["frac_in"], reverse=True)
scored_map = {s["ticker"]: s for s in all_scored}
print(f"  Scored {len(all_scored)} contracts across {len(city_members)} cities")
if failed_cities:
    print(f"  Failed ensemble fetch: {', '.join(failed_cities)}")
print()

# ── 3. Position health check ──
print("=" * 120)
print("  POSITION HEALTH CHECK (frac_in vs threshold)")
print("=" * 120)
print(f"  Daemon threshold: frac_in >= {MIN_FRAC_IN}")
print()

print(f"  {'Ticker':<36s} {'Qty':>4s} {'Side':>4s} {'Exp$':>7s} {'frac_in':>7s} "
      f"{'YES':>5s} {'Ens':>6s} {'Bracket':>8s} {'Status':<20s}")
print(f"  {'-' * 110}")

for ticker, info in sorted(held.items()):
    s = scored_map.get(ticker)
    if s:
        frac_str = f"{s['frac_in']:.3f}"
        yes_str = f"${s['yes_price']:.2f}"
        ens_str = f"{s['ens_mean']:.1f}F"
        bracket = f"{s['bracket_lo']:.0f}-{s['bracket_hi']:.0f}"
        if s['frac_in'] >= 0.70:
            status = "STRONG"
        elif s['frac_in'] >= MIN_FRAC_IN:
            status = "OK (above threshold)"
        elif s['frac_in'] >= 0.40:
            status = "WEAKENED (below thresh)"
        else:
            status = "WEAK — consider exit"
    else:
        # Not in scored universe — check market directly
        try:
            mkt = client.get_market(ticker)
            yb = mkt.get("yes_bid_dollars", "?")
            ya = mkt.get("yes_ask_dollars", "?")
            frac_str = "N/A"
            yes_str = f"b{yb}/a{ya}"
            ens_str = "?"
            bracket = "?"

            # If YES is very low (<5c), it's essentially won
            if yb is not None and float(yb) < 0.05:
                status = "WINNING (YES<5c)"
            elif ya is not None and float(ya) > 0.50:
                status = "AT RISK (YES>50c)"
            else:
                status = "NOT SCORED"
        except Exception:
            frac_str = "ERR"
            yes_str = "?"
            ens_str = "?"
            bracket = "?"
            status = "API ERROR"

    print(f"  {ticker:<36s} {info['qty']:>4d} {info['side']:>4s} ${info['exposure']:>6.2f} "
          f"{frac_str:>7s} {yes_str:>5s} {ens_str:>6s} {bracket:>8s} {status:<20s}")

# ── 4. New opportunities ──
print()
print("=" * 120)
print("  NEW OPPORTUNITIES (not held, frac_in >= 0.50, YES <= 30c)")
print("=" * 120)

new_opps = [s for s in all_scored
            if s["ticker"] not in held
            and s["frac_in"] >= 0.50
            and s["yes_price"] <= 0.30]

if new_opps:
    print(f"\n  {'#':>3s} {'Ticker':<36s} {'City':<15s} {'Bracket':>8s} {'frac_in':>7s} "
          f"{'YES':>5s} {'NOask':>5s} {'Sprd':>4s} {'Vol':>5s} "
          f"{'EnsMn':>6s} {'EnsSd':>5s}")
    print(f"  {'-' * 115}")
    for i, s in enumerate(new_opps, 1):
        spread_str = f"{s['spread']}c" if s['spread'] is not None else " -"
        bracket = f"{s['bracket_lo']:.0f}-{s['bracket_hi']:.0f}"
        marker = " <<<" if s['frac_in'] >= 0.70 else ""
        print(f"  {i:>3d} {s['ticker']:<36s} {s['city']:<15s} "
              f"{bracket:>8s} {s['frac_in']:>7.3f} "
              f"${s['yes_price']:.2f} ${s['no_ask']:.2f} {spread_str:>4s} {s['volume']:>5d} "
              f"{s['ens_mean']:>5.1f}F {s['ens_std']:>4.1f}F{marker}")
else:
    print("  No new qualifying opportunities found")

# ── 5. Full top-15 for context ──
print()
print("=" * 120)
print("  TOP 15 BY FRAC_IN (all contracts)")
print("=" * 120)

n_show = min(15, len(all_scored))
print(f"\n  {'#':>3s} {'Ticker':<36s} {'City':<15s} {'frac_in':>7s} "
      f"{'YES':>5s} {'Sprd':>4s} {'Vol':>5s} {'EnsMn':>6s} {'HELD?':>6s}")
print(f"  {'-' * 100}")
for i, s in enumerate(all_scored[:n_show], 1):
    spread_str = f"{s['spread']}c" if s['spread'] is not None else " -"
    held_str = "YES" if s['ticker'] in held else ""
    print(f"  {i:>3d} {s['ticker']:<36s} {s['city']:<15s} "
          f"{s['frac_in']:>7.3f} ${s['yes_price']:.2f} {spread_str:>4s} {s['volume']:>5d} "
          f"{s['ens_mean']:>5.1f}F {held_str:>6s}")

# ── Summary ──
total_exposure = sum(info["exposure"] for info in held.values())
print()
print("=" * 120)
print(f"  SUMMARY")
print(f"  Balance: ${balance_dollars:.2f} | Positions: {len(held)} | Exposure: ${total_exposure:.2f} "
      f"| Free: ${balance_dollars - total_exposure:.2f}")
qualifying_held = sum(1 for t in held if t in scored_map and scored_map[t]["frac_in"] >= MIN_FRAC_IN)
print(f"  Positions above threshold ({MIN_FRAC_IN}): {qualifying_held}/{len(held)}")
print(f"  New opportunities: {len(new_opps)}")
print("=" * 120)
