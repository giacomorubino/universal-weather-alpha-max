#!/usr/bin/env python3
"""Scan TODAY's same-day contracts for extreme edges."""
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
TARGET = date.today()
now_et = datetime.now(ZoneInfo("America/New_York"))
print(f"Time: {now_et.strftime('%H:%M:%S ET')}  Scanning: {TARGET} (same-day, settles tonight)")
print(f"CAVEAT: Same-day — ensemble is 00z vintage (~16-20h old), higher risk")
print()

env = load_env(ROOT / ".env")
pred_env = Path("/mnt/c/Users/giaco/projects/predmarket/.env")
if pred_env.exists():
    env.update({k: v for k, v in load_env(pred_env).items() if k not in env})
client = KalshiClient.from_env(env, mode="read")

contracts = discover_contracts(client, [TARGET], min_yes_price=0.01, max_yes_price=0.30)
contracts = [c for c in contracts if c.market_type == "B" and c.price_source == "bid_ask"]
print(f"Found {len(contracts)} B contracts with YES <= 30c and bid_ask quotes")
print()

city_members: dict[str, np.ndarray] = {}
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
        "no_ask": no_ask_f,
        "spread": contract.spread_cents,
        "volume": contract.volume,
        "n_members": feat.n_members,
        "frac_above": feat.frac_above,
        "frac_below": feat.frac_below,
    })

all_scored.sort(key=lambda x: x["frac_in"], reverse=True)

qual = [s for s in all_scored if s["frac_in"] >= 0.50]
extreme = [s for s in all_scored if s["frac_in"] >= 0.70]

print("=" * 115)
if extreme:
    print(f"  EXTREME EDGES (frac_in >= 0.70): {len(extreme)} contracts")
else:
    print(f"  No extreme edges (frac_in >= 0.70)")
print(f"  Standard qualifying (frac_in >= 0.50): {len(qual)} contracts")
print(f"  Total scored: {len(all_scored)}")
print("=" * 115)
print()

n_show = min(25, len(all_scored))
print(f"  Top {n_show} by frac_in:")
print(f"  {'#':>3s} {'Ticker':<34s} {'City':<15s} {'Bracket':>8s} {'frac_in':>7s} "
      f"{'YES':>5s} {'NOask':>5s} {'Sprd':>4s} {'Vol':>5s} "
      f"{'EnsMn':>6s} {'EnsSd':>5s} {'In/Ab/Bl':>10s}")
print(f"  {'-' * 112}")

for i, s in enumerate(all_scored[:n_show]):
    spread_str = f"{s['spread']}c" if s["spread"] is not None else " -"
    marker = " <<<" if s["frac_in"] >= 0.70 else (" **" if s["frac_in"] >= 0.50 else "")
    bracket = f"{s['bracket_lo']:.0f}-{s['bracket_hi']:.0f}"
    dist = f"{s['frac_in']:.0%}/{s['frac_above']:.0%}/{s['frac_below']:.0%}"
    print(f"  {i+1:>3d} {s['ticker']:<34s} {s['city']:<15s} "
          f"{bracket:>8s} {s['frac_in']:>7.3f} "
          f"${s['yes_price']:.2f} ${s['no_ask']:.2f} {spread_str:>4s} {s['volume']:>5d} "
          f"{s['ens_mean']:>5.1f}F {s['ens_std']:>4.1f}F {dist:>10s}{marker}")

if qual:
    print()
    print("  DETAIL on qualifying signals:")
    for s in qual:
        city = s["city"]
        m = city_members.get(city, np.array([]))
        v = m[np.isfinite(m)]
        if len(v) == 0:
            continue
        lo = s["bracket_lo"]
        hi = s["bracket_hi"]
        nws_lo = lo - 0.5
        nws_hi = hi + 0.5
        n_in = int(np.sum((v >= nws_lo) & (v < nws_hi)))
        n_above = int(np.sum(v >= nws_hi))
        n_below = int(np.sum(v < nws_lo))
        print(f"    {s['ticker']} ({s['city']})")
        print(f"      frac_in={s['frac_in']:.3f} | {n_in}/{len(v)} members in [{nws_lo:.1f}, {nws_hi:.1f})F")
        print(f"      Ensemble: mean={s['ens_mean']:.1f}F std={s['ens_std']:.1f}F "
              f"range=[{np.min(v):.1f}, {np.max(v):.1f}]F")
        print(f"      Market: YES=${s['yes_price']:.2f} NO_ask=${s['no_ask']:.2f} "
              f"spread={s['spread']}c vol={s['volume']}")
        print()
else:
    print("\n  No signals pass frac_in >= 0.50.")

if failed_cities:
    print(f"\n  Failed ensemble fetch: {', '.join(failed_cities)}")

# Also check our existing positions
print()
print("=" * 115)
print("  EXISTING POSITIONS (from earlier tonight)")
print("=" * 115)
our_tickers = [
    "KXHIGHDEN-26MAR21-B86.5",
    "KXHIGHMIA-26MAR21-B77.5",
    "KXHIGHTSEA-26MAR21-B48.5",
    "KXHIGHTOKC-26MAR21-B93.5",
    "KXHIGHTDAL-26MAR21-B90.5",
]
for ticker in our_tickers:
    match = [s for s in all_scored if s["ticker"] == ticker]
    if match:
        s = match[0]
        print(f"  {s['ticker']:<34s} frac_in={s['frac_in']:.3f} YES=${s['yes_price']:.2f} "
              f"ens_mean={s['ens_mean']:.1f}F")
    else:
        # Fetch current market price
        try:
            mkt = client.get_market(ticker)
            yb = mkt.get("yes_bid_dollars", "?")
            ya = mkt.get("yes_ask_dollars", "?")
            status = mkt.get("status", "?")
            print(f"  {ticker:<34s} YES_bid={yb} YES_ask={ya} status={status} "
                  f"(not in scored universe)")
        except Exception as e:
            print(f"  {ticker:<34s} ERROR: {e}")
