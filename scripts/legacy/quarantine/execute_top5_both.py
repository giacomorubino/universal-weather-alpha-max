#!/usr/bin/env python3
"""Execute top 5 signals from Mar 16 + top 5 from Mar 17."""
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
from uwam.risk.sizing import compute_order_size, kalshi_fee
from uwam.stations.registry import StationRegistry
from uwam.execution import (
    OrderIntent, QuoteSnapshot, ScoreSnapshot,
    OrderExecutor, ExecutionLogger,
)

ROOT = Path(__file__).resolve().parents[1]
config = StrategyConfig(mode=DeploymentMode.MICRO_LIVE, bankroll=969.54)

env = load_env(ROOT / ".env")
pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
env.update({k: v for k, v in pred_env.items() if k not in env})
client = KalshiClient.from_env(env, mode="trade")

bal = client.get_balance()
print(f"Balance: ${bal.get('balance', 0) / 100:.2f}")

# Check existing positions to avoid duplicates
existing = client.get_orders()
held = set()
for o in existing.get("orders", []):
    if o.get("status") in ("resting", "executed"):
        held.add(o["ticker"])
print(f"Already holding: {len(held)} tickers")


def get_top5(target, label):
    """Score and return top 5 new signals for a target date."""
    print(f"\n--- Scanning {label} (target={target}) ---")

    contracts = discover_contracts(client, [target],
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

    # Filter to new only, take top 5
    new_selected = [(c, contract_map[c.contract_id]) for c in selected
                    if c.contract_id not in held]
    return new_selected[:5]


# Get signals
mar16_top5 = get_top5(date(2026, 3, 16), "March 16")
mar17_top5 = get_top5(date(2026, 3, 17), "March 17")

all_signals = mar16_top5 + mar17_top5
print(f"\nTotal new signals to execute: {len(mar16_top5)} (Mar 16) + {len(mar17_top5)} (Mar 17) = {len(all_signals)}")

# Build intents
cycle_id = str(uuid.uuid4())[:12]
equity = config.bankroll
intents = []

for c, con in all_signals:
    n = compute_order_size(c.no_price, config, current_equity=equity, frac_in=c.score)
    if n == 0:
        continue

    fee = kalshi_fee(n, int(round(c.yes_price * 100)), config.kalshi_fee_rate)

    yb_cents = int(round(con.yes_bid * 100)) if con.yes_bid is not None else None
    ya_cents = int(round(con.yes_ask * 100)) if con.yes_ask is not None else None
    nb_cents = (100 - ya_cents) if ya_cents is not None else None
    na_cents = (100 - yb_cents) if yb_cents is not None else None
    spread = (na_cents - nb_cents) if (na_cents is not None and nb_cents is not None) else None
    no_ask_cents = na_cents if na_cents else int(round(c.no_price * 100))

    quote = QuoteSnapshot(
        ticker=con.ticker, snapshot_ts_utc=datetime.now(ZoneInfo("UTC")),
        yes_bid=yb_cents, yes_ask=ya_cents,
        no_bid=nb_cents, no_ask=na_cents,
        spread_cents=spread, price_source=con.price_source)

    score_snap = ScoreSnapshot(
        score=c.score, score_name=c.score_name,
        frac_in=c.features.frac_in, frac_above=c.features.frac_above,
        frac_below=c.features.frac_below, ens_mean=c.features.ens_mean,
        ens_std=c.features.ens_std, n_members=c.features.n_members)

    intent = OrderIntent.create(
        cycle_id=cycle_id, ticker=con.ticker, city=c.city,
        event_date=c.event_date, target_count=n,
        limit_price_cents=no_ask_cents, estimated_fee_dollars=fee,
        quote=quote, score=score_snap,
        strategy_name=config.strategy_name,
        strategy_version=config.strategy_version,
        deployment_mode=config.mode.value)
    intents.append(intent)

# Execute
print(f"\nExecuting {len(intents)} orders (LIVE)...\n")

exec_logger = ExecutionLogger(ROOT / "data" / "execution")
executor = OrderExecutor(client=client, config=config,
                         exec_logger=exec_logger, dry_run=False)

if intents:
    cycle = executor.execute_cycle(intents)

    print(f"  {'#':>2s}  {'Ticker':<34s} {'City':<15s} {'Date':<12s} {'Score':>6s} "
          f"{'$YES':>5s} {'$NO':>5s} {'Cts':>4s} {'Result':<10s}")
    print(f"  {'-' * 100}")
    for i, r in enumerate(cycle.results):
        it = r.intent
        yes_p = 1.0 - it.limit_price_cents / 100.0
        no_p = it.limit_price_cents / 100.0
        print(f"  {i+1:>2d}  {it.ticker:<34s} {it.city:<15s} {it.event_date:<12s} "
              f"{it.score.score:>6.3f} ${yes_p:.2f} ${no_p:.2f} "
              f"{it.target_count:>4d} {r.outcome:<10s}")

    print(f"\n  Filled: {cycle.n_filled} | Cancelled: {cycle.n_cancelled} | Failed: {cycle.n_failed}")

bal2 = client.get_balance()
print(f"  Balance: ${bal2.get('balance', 0) / 100:.2f}")
