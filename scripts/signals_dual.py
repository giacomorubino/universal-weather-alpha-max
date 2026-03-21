#!/usr/bin/env python3
"""Run signals for both today and tomorrow."""
import sys
from pathlib import Path
from datetime import date, datetime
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

env = load_env(ROOT / ".env")
pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
env.update({k: v for k, v in pred_env.items() if k not in env})
client = KalshiClient.from_env(env, mode="read")

now_et = datetime.now(ZoneInfo("America/New_York"))


def run_signals(target, label):
    print()
    print("=" * 100)
    print(f"  {label} — target_date={target} | scanned {now_et.strftime('%H:%M ET')}")
    print("=" * 100)

    contracts = discover_contracts(client, [target],
                                   min_yes_price=config.min_yes_price,
                                   max_yes_price=config.max_yes_price)
    contracts = [c for c in contracts if c.market_type in config.contract_types]

    if not contracts:
        print("  No B contracts found.")
        return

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
                target_date=target, timezone=station.tz)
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
            contract_id=contract.ticker, city=city, event_date=target.isoformat(),
            market_type=contract.market_type, yes_price=contract.yes_price,
            threshold_low=contract.threshold_low, threshold_high=contract.threshold_high,
            is_lower_tail=contract.is_lower_tail, features=feat)
        scored.append((cand, contract))

    scored.sort(key=lambda x: x[0].score, reverse=True)

    selector = CandidateSelector(config)
    all_cands = [c for c, _ in scored]
    selected = selector.select(all_cands)
    contract_map = {c.contract_id: con for c, con in scored}

    n_cities = len(set(c.city for c, _ in scored))
    n_blacklisted = len(all_cands) - len([c for c in all_cands
                                          if c.city not in config.city_blacklist])
    print(f"  {len(scored)} scored from {n_cities} cities | "
          f"{n_blacklisted} blacklisted | {len(selected)} selected")
    print()

    equity = config.bankroll
    top = selected[:10]

    print(f"  {'#':>2s}  {'Ticker':<34s} {'City':<15s} {'Score':>6s} "
          f"{'$YES':>5s} {'$NO':>5s} {'Sprd':>4s} "
          f"{'Cts':>4s} {'Cost':>7s} {'Fee':>5s} {'Vol':>6s}")
    print(f"  {'-' * 98}")

    total_cost = 0
    total_fee = 0
    total_cts = 0

    for i, c in enumerate(top):
        con = contract_map.get(c.contract_id)
        n = compute_order_size(c.no_price, config, current_equity=equity, frac_in=c.score)
        if n == 0:
            continue
        cost = n * c.no_price
        fee = kalshi_fee(n, int(round(c.yes_price * 100)), config.kalshi_fee_rate)
        total_cost += cost
        total_fee += fee
        total_cts += n

        spread_str = f"{con.spread_cents}c" if con and con.spread_cents is not None else "-"
        vol = con.volume if con else 0

        print(f"  {i+1:>2d}  {c.contract_id:<34s} {c.city:<15s} {c.score:>6.3f} "
              f"${c.yes_price:.2f} ${c.no_price:.2f} {spread_str:>4s} "
              f"{n:>4d} ${cost:>6.2f} ${fee:>4.2f} {vol:>6d}")

    if total_cts > 0:
        print(f"  {'-' * 98}")
        print(f"  Total: {total_cts} cts | ${total_cost:.2f} + ${total_fee:.2f} fees = "
              f"${total_cost+total_fee:.2f} outlay | ${equity-total_cost-total_fee:.2f} remaining")
    else:
        print("  No tradeable signals.")
    print("=" * 100)


run_signals(date(2026, 3, 16), "MARCH 16 (today — settlement tonight)")
run_signals(date(2026, 3, 17), "MARCH 17 (tomorrow — execute tonight 8-9pm ET)")
