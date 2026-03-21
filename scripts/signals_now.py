#!/usr/bin/env python3
"""Fresh signal scan — top 5 for tomorrow, ready for execution."""
import sys
from pathlib import Path
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from uwam.config.strategy import StrategyConfig
from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient
from uwam.data.market_discovery import discover_contracts
from uwam.forecasts.tmax_extractor import extract_member_tmax_v3
from uwam.features.geometry import compute_geometry_features
from uwam.signals.scorer import FracInScorer
from uwam.signals.selector import CandidateSelector
from uwam.risk.sizing import compute_order_size, kalshi_fee
from uwam.stations.registry import StationRegistry

ROOT = Path(__file__).resolve().parents[1]
config = StrategyConfig(bankroll=969.54)
TARGET = date.today() + timedelta(days=1)

env = load_env(ROOT / ".env")
pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
env.update({k: v for k, v in pred_env.items() if k not in env})
client = KalshiClient.from_env(env, mode="read")

now_et = datetime.now(ZoneInfo("America/New_York"))
print(f"Time: {now_et.strftime('%H:%M ET')}  Target: {TARGET}")
print()

contracts = discover_contracts(client, [TARGET],
                               min_yes_price=config.min_yes_price,
                               max_yes_price=config.max_yes_price)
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
            target_date=TARGET, timezone=station.tz)
        if members is None:
            city_members[city] = np.array([])
            continue
        city_members[city] = members

    members = city_members.get(city, np.array([]))
    valid = members[np.isfinite(members)] if len(members) > 0 else members
    if len(valid) < 10:
        continue

    feat = compute_geometry_features(members, contract.threshold_low,
                                     contract.threshold_high, contract.market_type,
                                     contract.is_lower_tail)
    if feat is None:
        continue

    cand = scorer.score_candidate(
        contract_id=contract.ticker, city=city, event_date=TARGET.isoformat(),
        market_type=contract.market_type, yes_price=contract.yes_price,
        threshold_low=contract.threshold_low, threshold_high=contract.threshold_high,
        is_lower_tail=contract.is_lower_tail, features=feat)
    scored.append((cand, contract))

scored.sort(key=lambda x: x[0].score, reverse=True)

# Apply selector (respects blacklist)
selector = CandidateSelector(config)
all_cands = [c for c, _ in scored]
selected = selector.select(all_cands)
contract_map = {c.contract_id: con for c, con in scored}

# Top 5
top5 = selected[:5]
equity = config.bankroll

print("=" * 100)
print(f"  TOP 5 SIGNALS — {TARGET} | Bankroll ${equity:.2f} | {config.allocation_pct}%/trade")
print("=" * 100)
print()
print(f"  {'#':>2s}  {'Ticker':<34s} {'City':<15s} {'Score':>6s} "
      f"{'$YES':>5s} {'$NO':>5s} {'Sprd':>4s} "
      f"{'Cts':>4s} {'Cost':>7s} {'Fee':>5s} {'NOask':>6s} {'Vol':>6s}")
print(f"  {'-' * 98}")

total_cost = 0
total_fee = 0
total_cts = 0

for i, c in enumerate(top5):
    con = contract_map.get(c.contract_id)
    n = compute_order_size(c.no_price, config, current_equity=equity, frac_in=c.score)
    if n == 0:
        continue
    cost = n * c.no_price
    fee = kalshi_fee(n, int(round(c.yes_price * 100)), config.kalshi_fee_rate)
    total_cost += cost
    total_fee += fee
    total_cts += n

    no_ask = f"${1.0 - con.yes_bid:.2f}" if con and con.yes_bid else "-"
    spread_str = f"{con.spread_cents}c" if con and con.spread_cents is not None else "-"
    vol = con.volume if con else 0

    print(f"  {i+1:>2d}  {c.contract_id:<34s} {c.city:<15s} {c.score:>6.3f} "
          f"${c.yes_price:.2f} ${c.no_price:.2f} {spread_str:>4s} "
          f"{n:>4d} ${cost:>6.2f} ${fee:>4.2f} {no_ask:>6s} {vol:>6d}")

print(f"  {'-' * 98}")
print(f"  Total: {total_cts} contracts | ${total_cost:.2f} cost | ${total_fee:.2f} fees | "
      f"${total_cost + total_fee:.2f} outlay | "
      f"${equity - total_cost - total_fee:.2f} remaining ({(equity-total_cost-total_fee)/equity*100:.0f}%)")
print()

# Ensemble context for each
print("  Ensemble context:")
for c in top5:
    city = c.city
    m = city_members.get(city, np.array([]))
    v = m[np.isfinite(m)]
    if len(v) == 0:
        continue
    bracket = f"[{c.threshold_low:.0f}-{c.threshold_high:.0f}]"
    print(f"    {city:<15s} mean={np.mean(v):.1f}F std={np.std(v):.1f}F "
          f"| {bracket} frac_in={c.score:.3f} = {c.score*100:.0f}% of members inside")
print("=" * 100)
