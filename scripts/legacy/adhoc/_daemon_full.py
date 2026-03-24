#!/usr/bin/env python3
"""Full daemon scan — positions health check + new signals for Mar 25."""
import sys
import time
from pathlib import Path
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient
from uwam.data.market_discovery import discover_contracts, parse_ticker
from uwam.forecasts.tmax_extractor import extract_member_tmax_v3
from uwam.features.geometry import compute_geometry_features
from uwam.stations.registry import StationRegistry
from uwam.risk.sizing import kalshi_fee
from uwam.premium.fetcher import fetch_multi_model
from uwam.premium.disagreement import compute_disagreement

ROOT = Path(__file__).resolve().parents[1]
ET = ZoneInfo("America/New_York")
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

now = datetime.now(ET)
today = date.today()
tomorrow = today + timedelta(days=1)

bal = client.get_balance()
print("=" * 110)
print("  UWAM DAEMON — FULL SCAN (positions + new signals)")
print("  Time: {}".format(now.strftime("%I:%M:%S %p ET, %A %B %d")))
print("  Balance: ${:.2f}".format(bal.get("balance", 0) / 100))
print("=" * 110)

# ══════════════════════════════════════════════════════════════
#  PART 1: CURRENT POSITIONS
# ══════════════════════════════════════════════════════════════
resp = client.get_positions()
positions = {}
for p in resp.get("market_positions", []):
    ticker = p.get("ticker", "")
    qty = int(float(str(p.get("position_fp", "0"))))
    if qty != 0:
        parsed = parse_ticker(ticker)
        exp = float(p.get("market_exposure_dollars", "0") or "0")
        positions[ticker] = {"qty": qty, "parsed": parsed, "exposure": exp}

# Group by date
by_date = {}
for t, info in positions.items():
    d = info["parsed"]["event_date"] if info["parsed"] else None
    if d not in by_date:
        by_date[d] = {}
    by_date[d][t] = info

held_set = set(positions.keys())
series_map = StationRegistry.series_to_city()

print("\n  POSITIONS: {} total".format(len(positions)))

for event_date in sorted(by_date.keys(), key=lambda x: x if x else date.min):
    date_positions = by_date[event_date]
    settled = event_date < today if event_date else False
    settling_today = event_date == today

    label = "SETTLED" if settled else ("TODAY" if settling_today else "PENDING")
    print("\n  {} [{}] — {} positions".format(event_date, label, len(date_positions)))
    print("  {:<36s} {:<14s} {:>5s} {:>8s} {:>7s} {:>7s} {:>6s} {}".format(
        "Ticker", "City", "Qty", "Exposure", "YES", "frac_in", "R", "Status"))
    print("  " + "-" * 100)

    for ticker, info in sorted(date_positions.items()):
        parsed = info["parsed"]
        if not parsed:
            print("  {:<36s} CANNOT PARSE".format(ticker))
            continue

        city = series_map.get(parsed.get("series", ""), "???")

        # Market state
        try:
            mkt = client.get_market(ticker)
            result_field = mkt.get("result", "")
            yb = mkt.get("yes_bid_dollars", "?")
            ya = mkt.get("yes_ask_dollars", "?")
            if result_field == "no":
                status = "WON"
                yes_str = "NO settled"
            elif result_field == "yes":
                status = "LOST"
                yes_str = "YES settled"
            elif result_field:
                status = "SETTLED={}".format(result_field)
                yes_str = result_field
            else:
                yes_str = "b{}/a{}".format(yb, ya)
                status = ""
        except Exception:
            yes_str = "?"
            status = "API ERR"

        # Fresh ensemble for unsettled positions
        fi_str = ""
        r_str = ""
        if not result_field and event_date and event_date >= today:
            station = StationRegistry.get(city)
            if station:
                members = extract_member_tmax_v3(
                    lat=station.lat, lon=station.lon,
                    target_date=event_date, timezone=station.tz, timeout=20)
                if members is not None:
                    features = compute_geometry_features(
                        members, parsed["threshold_low"], parsed["threshold_high"],
                        parsed["market_type"], False)
                    if features:
                        fi_str = "{:.3f}".format(features.frac_in)
                        if features.frac_in >= 0.55:
                            status = "STRONG" if features.frac_in >= 0.70 else "OK"
                        elif features.frac_in >= 0.30:
                            status = "WEAKENED"
                        else:
                            status = "WEAK"
                time.sleep(0.3)

        print("  {:<36s} {:<14s} {:>5d} ${:>7.2f} {:>7s} {:>7s} {:>6s} {}".format(
            ticker, city, info["qty"], info["exposure"],
            yes_str, fi_str, r_str, status))

# Resting orders
orders = client.get_orders()
resting = [o for o in orders.get("orders", [])
           if o.get("status") == "resting" and int(float(o.get("remaining_count_fp", "0"))) > 0]
if resting:
    print("\n  RESTING ORDERS: {}".format(len(resting)))
    for o in resting:
        print("    {} {} {} {}x @NO${} remaining={}".format(
            o.get("ticker", ""), o.get("action", ""), o.get("side", ""),
            o.get("initial_count_fp", ""), o.get("no_price_dollars", ""),
            o.get("remaining_count_fp", "")))

# ══════════════════════════════════════════════════════════════
#  PART 2: NEW SIGNALS FOR TOMORROW
# ══════════════════════════════════════════════════════════════
print()
print("=" * 110)
print("  NEW SIGNALS — Target: {} (tomorrow)".format(tomorrow))
print("=" * 110)

contracts = discover_contracts(client, [tomorrow], cities=None,
                                min_yes_price=0.03, max_yes_price=MAX_YES_PRICE)
contracts = [c for c in contracts if c.market_type == "B"
             and c.city not in CITY_EXCLUDE
             and c.price_source == "bid_ask"]
print("\n  Discovered: {} B contracts".format(len(contracts)))

if not contracts:
    print("  No contracts available for {}".format(tomorrow))
else:
    # Score with ECMWF
    city_members = {}
    scored = []
    for contract in contracts:
        city = contract.city
        if city not in city_members:
            station = StationRegistry.get(city)
            if not station:
                city_members[city] = None
                continue
            members = extract_member_tmax_v3(
                lat=station.lat, lon=station.lon,
                target_date=tomorrow, timezone=station.tz, timeout=20)
            city_members[city] = members
            time.sleep(0.3)

        members = city_members.get(city)
        if members is None:
            continue
        valid = members[np.isfinite(members)]
        if len(valid) < 30:
            continue

        features = compute_geometry_features(
            members, contract.threshold_low, contract.threshold_high,
            contract.market_type, contract.is_lower_tail)
        if features is None:
            continue
        scored.append((features, contract))

    scored.sort(key=lambda x: x[0].frac_in, reverse=True)

    print("  Scored: {} | Pass >= 0.55: {}".format(
        len(scored), sum(1 for f, c in scored if f.frac_in >= MIN_FRAC_IN)))

    # Show top signals
    n_show = min(15, len(scored))
    print()
    print("  {:>3s} {:<36s} {:<14s} {:>7s} {:>6s} {:>5s} {:>5s} {:>5s} {}".format(
        "#", "Ticker", "City", "frac_in", "EnsMn", "Std", "Above", "YES", ""))
    print("  " + "-" * 95)

    for i, (f, c) in enumerate(scored[:n_show]):
        marker = ""
        if f.frac_in >= STRONG_FRAC_IN:
            marker = ">>> STRONG"
        elif f.frac_in >= MIN_FRAC_IN:
            marker = ">>> SIGNAL"
        print("  {:>3d} {:<36s} {:<14s} {:>7.3f} {:>5.1f}F {:>5.1f} {:>5.3f} ${:.2f} {}".format(
            i + 1, c.ticker, c.city, f.frac_in,
            f.ens_mean, f.ens_std, f.frac_above, c.yes_price, marker))

    # Qualifying
    qualifying = [(f, c) for f, c in scored if f.frac_in >= MIN_FRAC_IN]
    if qualifying:
        print("\n  QUALIFYING ({})".format(len(qualifying)))
        for f, c in qualifying:
            no = 1.0 - (c.yes_bid or c.yes_price)
            n = int(FIXED_NOTIONAL / no) if no > 0.01 else 0
            tier = "STRONG" if f.frac_in >= STRONG_FRAC_IN else "STANDARD"
            print("    {} {} fi={:.3f} {}x NO @${:.2f} | {}".format(
                c.ticker, c.city, f.frac_in, n, no, tier))

print()
print("=" * 110)
