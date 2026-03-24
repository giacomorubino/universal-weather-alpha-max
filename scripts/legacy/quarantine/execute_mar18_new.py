#!/usr/bin/env python3
"""Execute new Mar 18 signals + add $16 to Phoenix."""
import sys
import uuid
from pathlib import Path
from datetime import date, datetime
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from uwam.config.strategy import StrategyConfig, DeploymentMode
from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient
from uwam.data.market_discovery import discover_contracts
from uwam.forecasts.tmax_extractor import extract_member_tmax_v3
from uwam.features.geometry import compute_geometry_features
from uwam.signals.scorer import FracInScorer
from uwam.signals.selector import CandidateSelector
from uwam.risk.sizing import kalshi_fee
from uwam.stations.registry import StationRegistry
from uwam.execution import (
    OrderIntent, QuoteSnapshot, ScoreSnapshot,
    OrderExecutor, ExecutionLogger,
)

ROOT = Path(__file__).resolve().parents[1]
TARGET = date(2026, 3, 18)
config = StrategyConfig(mode=DeploymentMode.MICRO_LIVE, bankroll=636.51)

env = load_env(ROOT / ".env")
pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
env.update({k: v for k, v in pred_env.items() if k not in env})
client = KalshiClient.from_env(env, mode="trade")

bal = client.get_balance()
print(f"Balance: ${bal.get('balance', 0) / 100:.2f}")

# Check existing Mar 18 positions
existing = client.get_orders()
held = set()
for o in existing.get("orders", []):
    if "26MAR18" in o.get("ticker", "") and o.get("status") in ("resting", "executed"):
        held.add(o["ticker"])
print(f"Already holding Mar 18: {held}")

# Discover + score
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

selector = CandidateSelector(config)
all_cands = [c for c, _ in scored]
selected = selector.select(all_cands)
contract_map = {c.contract_id: con for c, con in scored}

# Find new signals (not already held)
new_signals = [(c, contract_map[c.contract_id]) for c in selected
               if c.contract_id not in held]

print(f"\nTop 5 signals:")
for c in selected:
    status = "HELD" if c.contract_id in held else "NEW"
    print(f"  {c.contract_id:<34s} score={c.score:.3f} YES=${c.yes_price:.2f} {status}")

# Build orders: new signals + Phoenix top-up
cycle_id = str(uuid.uuid4())[:12]
intents = []

def make_intent(ticker, con, n_contracts, city, score_val, features):
    fee = kalshi_fee(n_contracts, int(round(con.yes_price * 100)), config.kalshi_fee_rate)
    yb = int(round(con.yes_bid * 100)) if con.yes_bid else None
    ya = int(round(con.yes_ask * 100)) if con.yes_ask else None
    nb = (100 - ya) if ya else None
    na = (100 - yb) if yb else None
    spread = (na - nb) if (na and nb) else None
    no_ask = na if na else int(round((1 - con.yes_price) * 100))

    quote = QuoteSnapshot(ticker=ticker, snapshot_ts_utc=datetime.now(ZoneInfo("UTC")),
                          yes_bid=yb, yes_ask=ya, no_bid=nb, no_ask=na,
                          spread_cents=spread, price_source=con.price_source)
    score_snap = ScoreSnapshot(score=score_val, score_name="frac_in",
                               frac_in=features.frac_in, frac_above=features.frac_above,
                               frac_below=features.frac_below, ens_mean=features.ens_mean,
                               ens_std=features.ens_std, n_members=features.n_members)
    return OrderIntent.create(
        cycle_id=cycle_id, ticker=ticker, city=city,
        event_date=TARGET.isoformat(), target_count=n_contracts,
        limit_price_cents=no_ask, estimated_fee_dollars=fee,
        quote=quote, score=score_snap,
        strategy_name=config.strategy_name, strategy_version=config.strategy_version,
        deployment_mode=config.mode.value)

# 1. New signals
for c, con in new_signals:
    from uwam.risk.sizing import compute_order_size
    n = compute_order_size(c.no_price, config, current_equity=config.bankroll, frac_in=c.score)
    if n == 0:
        continue
    intents.append(make_intent(con.ticker, con, n, c.city, c.score, c.features))

# 2. Phoenix top-up: $16 more exposure
phx_ticker = "KXHIGHTPHX-26MAR18-B101.5"
phx_con = contract_map.get(phx_ticker)
if phx_con:
    phx_no = 1.0 - phx_con.yes_price
    phx_n = int(16.0 / phx_no)
    phx_cand = [c for c in all_cands if c.contract_id == phx_ticker]
    if phx_cand and phx_n > 0:
        intents.append(make_intent(phx_ticker, phx_con, phx_n, "Phoenix",
                                   phx_cand[0].score, phx_cand[0].features))
        print(f"\n  Phoenix top-up: {phx_n}x @ NO=${phx_no:.2f} = ${phx_n * phx_no:.2f}")

# Execute
print(f"\nExecuting {len(intents)} orders (LIVE)...\n")

exec_logger = ExecutionLogger(ROOT / "data" / "execution")
executor = OrderExecutor(client=client, config=config,
                         exec_logger=exec_logger, dry_run=False)

if intents:
    cycle = executor.execute_cycle(intents)
    for i, r in enumerate(cycle.results):
        it = r.intent
        yes_p = 1.0 - it.limit_price_cents / 100.0
        no_p = it.limit_price_cents / 100.0
        print(f"  {i+1}. {it.ticker:<34s} {it.city:<15s} {it.target_count:>4d}x "
              f"${no_p:.2f} {r.outcome}")
    print(f"\n  Filled: {cycle.n_filled} | Cancelled: {cycle.n_cancelled} | Failed: {cycle.n_failed}")

bal2 = client.get_balance()
print(f"  Balance: ${bal2.get('balance', 0) / 100:.2f}")
