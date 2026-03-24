#!/usr/bin/env python3
"""Full signal table with all scored contracts + capital allocation."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from datetime import date, datetime
from zoneinfo import ZoneInfo
import numpy as np

from uwam.config.strategy import StrategyConfig, DeploymentMode
from uwam.config.env import load_env
from uwam.stations.registry import StationRegistry
from uwam.data.kalshi_client import KalshiClient
from uwam.data.market_discovery import discover_contracts
from uwam.forecasts.tmax_extractor import extract_member_tmax_v3
from uwam.features.geometry import compute_geometry_features
from uwam.signals.scorer import FracInScorer
from uwam.signals.selector import CandidateSelector
from uwam.risk.sizing import compute_order_size, kalshi_fee

ROOT = Path(__file__).resolve().parents[1]
BANKROLL = 969.54
TARGET = date(2026, 3, 16)
config = StrategyConfig(mode=DeploymentMode.SHADOW, bankroll=BANKROLL)

env = load_env(ROOT / ".env")
pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
env.update({k: v for k, v in pred_env.items() if k not in env})
client = KalshiClient.from_env(env, mode="read")

contracts = discover_contracts(client, [TARGET], min_yes_price=0.02, max_yes_price=0.98)
# B-only per config
contracts = [c for c in contracts if c.market_type in config.contract_types]

scorer = FracInScorer()
scored = []
city_members = {}

for contract in contracts:
    city = contract.city
    if city not in city_members:
        station = StationRegistry.get(city)
        if station is None:
            continue
        members = extract_member_tmax_v3(
            lat=station.lat, lon=station.lon,
            target_date=TARGET, timezone=station.tz,
        )
        if members is None:
            city_members[city] = np.array([])
            continue
        city_members[city] = members

    members = city_members.get(city, np.array([]))
    valid_members = members[np.isfinite(members)] if len(members) > 0 else members
    if len(valid_members) < 10:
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
        yes_price=contract.yes_price, threshold_low=contract.threshold_low,
        threshold_high=contract.threshold_high, is_lower_tail=contract.is_lower_tail,
        features=features,
    )
    scored.append((candidate, contract))

scored.sort(key=lambda x: x[0].score, reverse=True)

# Ensemble summary
print()
print("=" * 90)
print("  ECMWF IFS025 V3 Ensemble — March 16, 2026")
print("=" * 90)
for city in sorted(city_members.keys()):
    m = city_members[city]
    v = m[np.isfinite(m)]
    if len(v) == 0:
        continue
    p10, p50, p90 = np.percentile(v, [10, 50, 90])
    print(f"  {city:<18s} mean={np.mean(v):5.1f}F  std={np.std(v):4.1f}F  "
          f"[P10={p10:.0f} | P50={p50:.0f} | P90={p90:.0f}]  n={len(v)}")

# Full signal table
print()
print("=" * 90)
print(f"  ALL {len(scored)} SCORED B CONTRACTS — ranked by frac_in")
print("=" * 90)
print(f"  {'#':>2s}  {'Ticker':<32s} {'City':<15s} "
      f"{'frac_in':>7s} {'frac_ab':>7s} {'frac_bl':>7s} "
      f"{'$YES':>5s} {'$NO':>5s} {'Sprd':>4s} {'Vol':>5s}")
print(f"  {'-' * 88}")

for i, (c, con) in enumerate(scored):
    f = c.features
    spread_str = f"{con.spread_cents:>3d}c" if con.spread_cents is not None else "  -"
    print(f"  {i+1:>2d}  {c.contract_id:<32s} {c.city:<15s} "
          f"{f.frac_in:>7.3f} {f.frac_above:>7.3f} {f.frac_below:>7.3f} "
          f"${c.yes_price:>4.2f} ${c.no_price:>4.2f} {spread_str} {con.volume:>5d}")

# Selected + sized
selector = CandidateSelector(config)
all_cands = [c for c, _ in scored]
selected = selector.select(all_cands)
contract_map = {c.contract_id: con for c, con in scored}

print()
print("=" * 90)
print(f"  SELECTED TOP-{config.top_k} — bankroll ${BANKROLL:.2f}, alloc {config.allocation_pct}%/trade")
print("=" * 90)
equity = BANKROLL
alloc = equity * config.allocation_pct / 100.0
print(f"  Per-trade: ${alloc:.2f}")
print()
print(f"  {'#':>2s}  {'Ticker':<32s} {'City':<15s} {'Score':>6s} "
      f"{'$YES':>5s} {'$NO':>5s} {'Cts':>4s} {'Cost':>7s} {'Fee':>5s} "
      f"{'Sprd':>4s} {'NOask':>6s}")
print(f"  {'-' * 98}")

total_cost = 0.0
total_fees = 0.0
total_cts = 0
rows = []

for i, c in enumerate(selected):
    con = contract_map.get(c.contract_id)
    n = compute_order_size(c.no_price, config, current_equity=equity, frac_in=c.score)
    if n == 0:
        continue
    cost = n * c.no_price
    fee = kalshi_fee(n, int(round(c.yes_price * 100)), config.kalshi_fee_rate)
    total_cost += cost
    total_fees += fee
    total_cts += n

    # NO ask for aggressive crossing
    no_ask_str = "-"
    if con and con.yes_bid is not None:
        no_ask = 1.0 - con.yes_bid
        no_ask_str = f"${no_ask:.2f}"

    spread_str = f"{con.spread_cents:>3d}c" if con and con.spread_cents is not None else "  -"

    print(f"  {i+1:>2d}  {c.contract_id:<32s} {c.city:<15s} {c.score:>6.3f} "
          f"${c.yes_price:>4.2f} ${c.no_price:>4.2f} {n:>4d} ${cost:>6.2f} ${fee:>4.2f} "
          f"{spread_str} {no_ask_str:>6s}")
    rows.append((c, con, n, cost, fee))

print(f"  {'-' * 98}")
print()
print("=" * 90)
print("  CAPITAL SUMMARY")
print("=" * 90)
print(f"  Trades:            {len(rows)}")
print(f"  Total contracts:   {total_cts}")
print(f"  Capital deployed:  ${total_cost:.2f}")
print(f"  Estimated fees:    ${total_fees:.2f}")
print(f"  Total outlay:      ${total_cost + total_fees:.2f}")
print(f"  Remaining:         ${equity - total_cost - total_fees:.2f} "
      f"({(equity - total_cost - total_fees) / equity * 100:.1f}%)")
print()
print(f"  MAX PROFIT (all NO win): +${total_cts - total_cost - total_fees:.2f}")
print(f"  MAX LOSS (all NO lose):  -${total_cost + total_fees:.2f}")

# City exposure
print()
city_exp = {}
for c, con, n, cost, fee in rows:
    if c.city not in city_exp:
        city_exp[c.city] = {"n": 0, "cost": 0, "trades": 0}
    city_exp[c.city]["n"] += n
    city_exp[c.city]["cost"] += cost
    city_exp[c.city]["trades"] += 1

print(f"  {'City':<15s} {'Trades':>6s} {'Cts':>5s} {'Cost':>8s} {'%Bank':>7s}")
print(f"  {'-' * 45}")
for city in sorted(city_exp, key=lambda x: city_exp[x]["cost"], reverse=True):
    d = city_exp[city]
    print(f"  {city:<15s} {d['trades']:>6d} {d['n']:>5d} ${d['cost']:>7.2f} "
          f"{d['cost']/equity*100:>6.1f}%")
print("=" * 90)
