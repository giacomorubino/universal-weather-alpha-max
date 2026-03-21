#!/usr/bin/env python3
"""Comprehensive signal scan — all scored contracts with full details."""
import sys
from pathlib import Path
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient
from uwam.data.market_discovery import discover_contracts
from uwam.forecasts.tmax_extractor import extract_member_tmax_v3
from uwam.features.geometry import compute_geometry_features
from uwam.signals.scorer import FracInScorer
from uwam.stations.registry import StationRegistry
from uwam.risk.sizing import kalshi_fee

ROOT = Path(__file__).resolve().parents[1]
TARGET = date.today() + timedelta(days=1)
now_et = datetime.now(ZoneInfo("America/New_York"))
BANKROLL = 708.0

print(f"Time: {now_et.strftime('%H:%M:%S ET')}  Target date: {TARGET}")
print(f"Daemon filter: frac_in >= 0.50, YES < 30c, B-only, NO-only")
print(f"Bankroll: ${BANKROLL:.2f}")
print()

# Connect
env = load_env(ROOT / ".env")
pred_env_path = Path("/mnt/c/Users/giaco/projects/predmarket/.env")
if pred_env_path.exists():
    env.update({k: v for k, v in load_env(pred_env_path).items() if k not in env})
client = KalshiClient.from_env(env, mode="read")

# Discover
contracts = discover_contracts(client, [TARGET], min_yes_price=0.03, max_yes_price=0.30)
contracts = [c for c in contracts if c.market_type == "B"]
contracts_bidask = [c for c in contracts if c.price_source == "bid_ask"]
print(f"Discovered: {len(contracts)} B contracts, {len(contracts_bidask)} with bid_ask quotes")
print()

# Score
scorer = FracInScorer()
city_members: dict[str, np.ndarray] = {}
all_scored = []
failed_cities = []

for contract in contracts_bidask:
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

    all_scored.append({
        "ticker": contract.ticker,
        "city": city,
        "frac_in": feat.frac_in,
        "ens_mean": feat.ens_mean,
        "ens_std": feat.ens_std,
        "bracket": f"{contract.threshold_low:.0f}-{contract.threshold_high:.0f}",
        "yes_price": contract.yes_price,
        "no_price": contract.no_price,
        "yes_bid": contract.yes_bid,
        "yes_ask": contract.yes_ask,
        "spread_cents": contract.spread_cents,
        "volume": contract.volume,
        "frac_above": feat.frac_above,
        "frac_below": feat.frac_below,
        "z_lower": feat.z_lower,
        "z_upper": feat.z_upper,
        "mid_dist": feat.mid_dist,
        "n_members": feat.n_members,
    })

all_scored.sort(key=lambda x: x["frac_in"], reverse=True)

# ── Ensemble summary ──
print("=" * 115)
print("  ENSEMBLE SUMMARY PER CITY")
print("=" * 115)
print(f"  {'City':<18s} {'Members':>7s} {'Mean':>7s} {'Std':>6s} "
      f"{'Min':>7s} {'Max':>7s} {'Range':>7s}")
print(f"  {'-' * 62}")
for city in sorted(city_members.keys()):
    m = city_members[city]
    v = m[np.isfinite(m)] if len(m) > 0 else m
    if len(v) == 0:
        print(f"  {city:<18s} FAILED (no ensemble data)")
        continue
    print(f"  {city:<18s} {len(v):>7d} {np.mean(v):>6.1f}F {np.std(v):>5.1f}F "
          f"{np.min(v):>6.1f}F {np.max(v):>6.1f}F {np.max(v)-np.min(v):>6.1f}F")
if failed_cities:
    print(f"\n  Failed cities: {', '.join(failed_cities)}")
print()

# ── All scored contracts ──
n_qualifying = sum(1 for s in all_scored if s["frac_in"] >= 0.50)
print("=" * 115)
print(f"  ALL SCORED CONTRACTS ({len(all_scored)} total, sorted by frac_in desc)")
print(f"  Daemon filter passes (frac_in >= 0.50): {n_qualifying}")
print("=" * 115)
print()
print(f"  {'#':>3s} {'Ticker':<34s} {'City':<15s} {'Bracket':>8s} {'frac_in':>7s} "
      f"{'YES':>5s} {'NO':>5s} {'Sprd':>4s} {'Vol':>5s} "
      f"{'EnsMn':>6s} {'EnsSd':>5s} {'z_lo':>5s} {'z_hi':>5s} {'MdDst':>6s}")
print(f"  {'-' * 112}")

for i, s in enumerate(all_scored):
    spread_str = f"{s['spread_cents']}c" if s["spread_cents"] is not None else " -"
    marker = " ***" if s["frac_in"] >= 0.50 else ""
    print(f"  {i+1:>3d} {s['ticker']:<34s} {s['city']:<15s} {s['bracket']:>8s} "
          f"{s['frac_in']:>7.3f} "
          f"${s['yes_price']:.2f} ${s['no_price']:.2f} {spread_str:>4s} "
          f"{s['volume']:>5d} "
          f"{s['ens_mean']:>5.1f}F {s['ens_std']:>4.1f}F "
          f"{s['z_lower']:>5.1f} {s['z_upper']:>5.1f} "
          f"{s['mid_dist']:>+5.1f}F{marker}")

# ── Daemon qualifying signals ──
qualifying = [s for s in all_scored if s["frac_in"] >= 0.50]
print()
print("=" * 115)
print(f"  DAEMON QUALIFYING SIGNALS ({len(qualifying)} contracts pass frac_in >= 0.50)")
print("=" * 115)

if qualifying:
    KELLY_TIERS = [(0.80, 0.06, "aggr"), (0.60, 0.04, "std"), (0.50, 0.03, "cons")]
    MAX_PER_TRADE = 150.0
    print()
    print(f"  {'#':>2s}  {'Ticker':<34s} {'City':<15s} {'frac_in':>7s} "
          f"{'YES':>5s} {'NO_ask':>6s} {'Sprd':>4s} "
          f"{'Tier':>5s} {'Cts':>4s} {'Cost':>7s} {'Fee':>5s} "
          f"{'EnsMn':>6s} {'Bracket':>8s} {'Mbrs':>5s}")
    print(f"  {'-' * 112}")

    total_cost = 0.0
    total_fee = 0.0
    total_cts = 0
    for i, s in enumerate(qualifying):
        yes_bid = s["yes_bid"]
        no_ask = (1.0 - yes_bid) if yes_bid is not None else s["no_price"]
        frac_in = s["frac_in"]

        # Kelly tier
        pct = 0.03
        tier = "cons"
        for thresh, p, name in KELLY_TIERS:
            if frac_in >= thresh:
                pct = p
                tier = name
                break
        alloc = min(BANKROLL * pct, MAX_PER_TRADE)
        n = max(0, int(alloc / no_ask)) if no_ask > 0.01 else 0
        cost = n * no_ask
        fee = kalshi_fee(n, int(round(s["yes_price"] * 100)), 0.07) if n > 0 else 0
        total_cost += cost
        total_fee += fee
        total_cts += n

        spread_str = f"{s['spread_cents']}c" if s["spread_cents"] is not None else " -"
        print(f"  {i+1:>2d}  {s['ticker']:<34s} {s['city']:<15s} {frac_in:>7.3f} "
              f"${s['yes_price']:.2f} ${no_ask:.2f} {spread_str:>4s} "
              f"{tier:>5s} {n:>4d} ${cost:>6.2f} ${fee:>4.2f} "
              f"{s['ens_mean']:>5.1f}F {s['bracket']:>8s} {s['n_members']:>5d}")

    print(f"  {'-' * 112}")
    print(f"  TOTAL: {len(qualifying)} signals, {total_cts} contracts | "
          f"${total_cost:.2f} cost | ${total_fee:.2f} fees | "
          f"${total_cost+total_fee:.2f} outlay | "
          f"${BANKROLL - total_cost - total_fee:.2f} remaining")

    # Per-signal detail
    print()
    print("  SIGNAL DETAIL:")
    for i, s in enumerate(qualifying):
        city = s["city"]
        m = city_members.get(city, np.array([]))
        v = m[np.isfinite(m)]
        if len(v) == 0:
            continue
        lo = float(s["bracket"].split("-")[0])
        hi = float(s["bracket"].split("-")[1])
        nws_lo = lo - 0.5
        nws_hi = hi + 0.5
        n_in = int(np.sum((v >= nws_lo) & (v < nws_hi)))
        n_above = int(np.sum(v >= nws_hi))
        n_below = int(np.sum(v < nws_lo))

        print(f"    {i+1}. {s['ticker']} ({s['city']})")
        print(f"       Bracket [{lo:.0f}, {hi:.0f}]F → NWS window [{nws_lo:.1f}, {nws_hi:.1f})F")
        print(f"       Ensemble: mean={s['ens_mean']:.1f}F std={s['ens_std']:.1f}F "
              f"range=[{np.min(v):.1f}, {np.max(v):.1f}]F")
        print(f"       Members: {n_in}/{len(v)} inside ({s['frac_in']:.1%}), "
              f"{n_above} above ({s['frac_above']:.1%}), "
              f"{n_below} below ({s['frac_below']:.1%})")
        print(f"       z-scores: lower={s['z_lower']:.2f} upper={s['z_upper']:.2f}")
        print(f"       Market: YES=${s['yes_price']:.2f} spread={s['spread_cents']}c vol={s['volume']}")
        print()
else:
    print("  No signals pass the daemon filter right now.")
    print()
