#!/usr/bin/env python3
"""Run frac_in V3 strategy — shadow or live mode.

REMEDIATED: Uses RemediatedConfig (no data-mined blacklist, fixed notional,
finite risk limits). This is the single canonical live/shadow runner.

Recommended trading window: 6:00-6:30 PM ET
  - 12z ECMWF ensemble arrives at Open-Meteo ~5:55 PM ET (~10h age)
  - 18z ensemble is NOT available on Open-Meteo (empirically verified)
  - By 9 PM ET the 12z forecast is already ~13h stale
  - Next fresh data (00z) doesn't arrive until ~4:30 AM ET

Full pipeline:
  1. Connect to Kalshi API
  2. Discover live weather contracts (B-only, quoted, all cities)
  3. Fetch ECMWF 51-member ensemble + V3 quadratic interpolation
  4. Compute geometry features + score (frac_in, NWS-aligned)
  5. Select top-k NO trades (k=10, no city blacklist)
  6. Size with fixed notional ($25/trade)
  7. Build OrderIntents with quote/score snapshots
  8. Execute through safety checks → submit or dry-run
  9. Log everything to JSONL + print dashboard

Usage (WSL):
    python scripts/run_shadow.py                        # shadow (tomorrow)
    python scripts/run_shadow.py --target-date 2026-03-20
    python scripts/run_shadow.py --live --bankroll 500   # REAL orders
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from uwam.config.remediated import RemediatedConfig, DeploymentMode
from uwam.config.env import load_env
from uwam.stations.registry import StationRegistry
from uwam.data.kalshi_client import KalshiClient
from uwam.data.market_discovery import discover_contracts
from uwam.forecasts.tmax_extractor import extract_member_tmax_v3
from uwam.features.geometry import compute_geometry_features
from uwam.signals.scorer import FracInScorer, ScoredCandidate
from uwam.signals.selector import CandidateSelector
from uwam.risk.sizing import compute_order_size, kalshi_fee
from uwam.risk.limits import RiskLimits
from uwam.execution import (
    OrderIntent, QuoteSnapshot, ScoreSnapshot,
    OrderExecutor, ExecutionLogger,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("uwam")

ROOT = Path(__file__).resolve().parents[1]


def run_pipeline(config: RemediatedConfig, target_date: date,
                 cities: list[str] | None = None,
                 live: bool = False):
    """Run one full pipeline cycle."""
    now_et = datetime.now(ZoneInfo("America/New_York"))
    cycle_id = str(uuid.uuid4())[:12]

    print("=" * 70)
    print(f"  UWAM V1 — frac_in V3 | B-only | NO side")
    print(f"  Mode: {'LIVE' if live else 'SHADOW'} | Target: {target_date}")
    print(f"  Time: {now_et.strftime('%H:%M ET')} | Cycle: {cycle_id}")
    sizing_desc = f"Kelly {config.kelly_fraction:.0%}" if config.sizing_mode == "kelly" else f"{getattr(config, 'allocation_pct', 2.0)}%"
    print(f"  Bankroll: ${config.bankroll:.2f} | Sizing: {sizing_desc}")
    print("=" * 70)

    # 1. Connect to Kalshi
    print("\n[1] Connecting to Kalshi...")
    env = load_env(ROOT / ".env")
    pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
    env.update({k: v for k, v in pred_env.items() if k not in env})

    try:
        if live:
            client = KalshiClient.from_env(env, mode="trade")
            bal = client.get_balance()
            balance = bal.get("balance", 0)
            print(f"  Connected (TRADING) — balance: ${balance / 100:.2f}")
        else:
            client = KalshiClient.from_env(env, mode="read")
            print("  Connected (read-only)")
    except Exception as e:
        logger.error("Kalshi connection failed: %s", e)
        print(f"  ERROR: {e}")
        return

    # 2. Discover contracts (B-only, whitelisted cities, quoted only)
    print(f"\n[2] Discovering contracts for {target_date}...")
    city_filter = cities or config.city_whitelist or None
    contracts = discover_contracts(
        client, [target_date], cities=city_filter,
        min_yes_price=config.min_yes_price,
        max_yes_price=config.max_yes_price,
    )

    # Filter to B-only per config
    contracts = [c for c in contracts if c.market_type in config.contract_types]

    # Filter to quoted only
    if config.require_quoted:
        contracts = [c for c in contracts if c.price_source not in ("nominal", "")]

    n_cities = len(set(c.city for c in contracts))
    price_sources = {}
    for c in contracts:
        price_sources[c.price_source] = price_sources.get(c.price_source, 0) + 1
    src_str = ", ".join(f"{k}:{v}" for k, v in sorted(price_sources.items()))
    print(f"  Found {len(contracts)} B contracts across {n_cities} cities")
    print(f"  Price sources: {src_str}")

    if not contracts:
        print("  No eligible contracts found. Exiting.")
        return

    # 3. Fetch V3 ensemble + compute features + score
    print(f"\n[3] Fetching V3 ensembles + scoring...")
    scorer = FracInScorer()
    scored_pairs = []  # (ScoredCandidate, DiscoveredContract)
    city_members = {}

    for contract in contracts:
        city = contract.city
        if city not in city_members:
            station = StationRegistry.get(city)
            if station is None:
                continue
            members = extract_member_tmax_v3(
                lat=station.lat, lon=station.lon,
                target_date=target_date, timezone=station.tz,
            )
            if members is None:
                logger.warning("  %s: no ensemble data", city)
                city_members[city] = np.array([])
                continue
            city_members[city] = members
            valid_count = int(np.sum(np.isfinite(members)))
            print(f"  {city}: {valid_count} members, "
                  f"mean={np.nanmean(members):.1f}F, std={np.nanstd(members):.1f}F")

            # Data quality veto
            if valid_count < config.min_valid_members:
                logger.warning("  %s: only %d valid members (need %d), skipping",
                               city, valid_count, config.min_valid_members)
                city_members[city] = np.array([])
                continue

        members = city_members.get(city, np.array([]))
        valid_members = members[np.isfinite(members)] if len(members) > 0 else members
        if len(valid_members) < config.min_valid_members:
            continue

        features = compute_geometry_features(
            members,
            contract.threshold_low,
            contract.threshold_high,
            contract.market_type,
            contract.is_lower_tail,
        )
        if features is None:
            continue

        candidate = scorer.score_candidate(
            contract_id=contract.ticker,
            city=city,
            event_date=target_date.isoformat(),
            market_type=contract.market_type,
            yes_price=contract.yes_price,
            threshold_low=contract.threshold_low,
            threshold_high=contract.threshold_high,
            is_lower_tail=contract.is_lower_tail,
            features=features,
        )
        scored_pairs.append((candidate, contract))

    print(f"  Scored {len(scored_pairs)} candidates")

    # 4. Select top-k
    print(f"\n[4] Selecting top-{config.top_k}...")
    selector = CandidateSelector(config)
    all_candidates = [c for c, _ in scored_pairs]
    selected = selector.select(all_candidates)
    print(f"  Selected {len(selected)} trades")

    if not selected:
        print("  No trades selected. Exiting.")
        _log_shadow(config, target_date, all_candidates, selected, live, cycle_id)
        return

    # 5. Build OrderIntents
    print(f"\n[5] Building orders...")
    risk = RiskLimits(config=config)
    risk.peak_equity = config.bankroll

    # Map selected candidates back to contracts
    contract_map = {c.contract_id: con for c, con in scored_pairs}
    intents = []

    for c in selected:
        con = contract_map.get(c.contract_id)
        if con is None:
            continue

        n_contracts = compute_order_size(
            c.no_price, config,
            current_equity=config.bankroll,
            frac_in=c.features.frac_in if c.features else 0.0,
        )
        if n_contracts == 0:
            continue

        notional = n_contracts * c.no_price

        fee = kalshi_fee(n_contracts, int(round(c.yes_price * 100)), config.kalshi_fee_rate)

        # Determine limit price: aggressive NO at ask (cross the spread)
        # NO ask = 100 - yes_bid (in cents). yes_bid is in dollars.
        if con.yes_bid is not None:
            no_ask_cents = 100 - int(round(con.yes_bid * 100))
        else:
            no_ask_cents = int(round(c.no_price * 100))

        # Build quote snapshot (convert dollars to cents for consistency)
        yb_cents = int(round(con.yes_bid * 100)) if con.yes_bid is not None else None
        ya_cents = int(round(con.yes_ask * 100)) if con.yes_ask is not None else None
        nb_cents = (100 - ya_cents) if ya_cents is not None else None
        na_cents = (100 - yb_cents) if yb_cents is not None else None
        spread = (na_cents - nb_cents) if (na_cents is not None and nb_cents is not None) else None

        quote = QuoteSnapshot(
            ticker=con.ticker,
            snapshot_ts_utc=datetime.now(ZoneInfo("UTC")),
            yes_bid=yb_cents,
            yes_ask=ya_cents,
            no_bid=nb_cents,
            no_ask=na_cents,
            spread_cents=spread,
            price_source=con.price_source,
        )

        score_snap = ScoreSnapshot(
            score=c.score,
            score_name=c.score_name,
            frac_in=c.features.frac_in,
            frac_above=c.features.frac_above,
            frac_below=c.features.frac_below,
            ens_mean=c.features.ens_mean,
            ens_std=c.features.ens_std,
            n_members=c.features.n_members,
        )

        intent = OrderIntent.create(
            cycle_id=cycle_id,
            ticker=con.ticker,
            city=c.city,
            event_date=target_date.isoformat(),
            target_count=n_contracts,
            limit_price_cents=no_ask_cents,
            estimated_fee_dollars=fee,
            quote=quote,
            score=score_snap,
            strategy_name=config.strategy_name,
            strategy_version=config.strategy_version,
            deployment_mode=config.mode.value,
        )
        intents.append(intent)

        risk.record_trade(c.city, notional)

    # 6. Execute through execution layer
    print(f"\n[6] Executing {len(intents)} orders ({'LIVE' if live else 'DRY RUN'})...")
    exec_logger = ExecutionLogger(ROOT / "data" / "execution")
    executor = OrderExecutor(
        client=client,
        config=config,
        exec_logger=exec_logger,
        dry_run=not live,
    )

    if intents:
        cycle = executor.execute_cycle(intents)

        # Dashboard
        print(f"\n  {'#':>2s}  {'Ticker':<28s} {'City':<12s} {'Score':>6s} "
              f"{'YES':>5s} {'NO':>5s} {'Cts':>4s} {'Cost':>7s} {'Fee':>5s} {'Result':<10s}")
        print(f"  {'-' * 95}")

        for i, r in enumerate(cycle.results):
            intent = r.intent
            yes_p = 1.0 - intent.limit_price_cents / 100.0
            no_p = intent.limit_price_cents / 100.0
            print(f"  {i+1:>2d}  {intent.ticker:<28s} {intent.city:<12s} "
                  f"{intent.score.score:>6.3f} "
                  f"${yes_p:.2f} "
                  f"${no_p:.2f} "
                  f"{intent.target_count:>4d} "
                  f"${intent.max_cost_cents/100:>6.2f} "
                  f"${intent.estimated_fee_dollars:>4.2f} "
                  f"{r.outcome:<10s}")

        print(f"\n  Filled: {cycle.n_filled} | Cancelled: {cycle.n_cancelled} | "
              f"Dry run: {cycle.n_dry_run} | Failed: {cycle.n_failed}")
    else:
        print("  No intents built (all blocked by risk limits)")

    # 7. Log
    _log_shadow(config, target_date, all_candidates, selected, live, cycle_id,
                [{"ticker": i.ticker, "city": i.city, "score": i.score.score,
                  "count": i.target_count, "price_cents": i.limit_price_cents,
                  "fee": i.estimated_fee_dollars}
                 for i in intents])
    print(f"\n{'=' * 70}")


def _log_shadow(config, target_date, scored, selected, live, cycle_id,
                orders=None):
    """Write shadow log to JSONL."""
    log_dir = ROOT / "data" / "shadow"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"shadow_{target_date.isoformat()}.jsonl"

    record = {
        "timestamp": datetime.now(ZoneInfo("UTC")).isoformat(),
        "target_date": target_date.isoformat(),
        "cycle_id": cycle_id,
        "mode": "live" if live else "shadow",
        "strategy": config.strategy_name,
        "version": config.strategy_version,
        "bankroll": config.bankroll,
        "n_scored": len(scored),
        "n_selected": len(selected),
        "n_orders": len(orders) if orders else 0,
        "orders": orders or [],
        "selected": [
            {"ticker": s.contract_id, "city": s.city, "score": s.score,
             "yes_price": s.yes_price, "market_type": s.market_type}
            for s in selected
        ],
    }

    with open(log_path, "a") as f:
        f.write(json.dumps(record, default=str) + "\n")
    logger.info("Shadow log: %s", log_path)


def main():
    parser = argparse.ArgumentParser(description="UWAM V3 Remediated Shadow/Live Runner")
    parser.add_argument("--target-date", type=str, default=None,
                        help="Target date YYYY-MM-DD (default: tomorrow)")
    parser.add_argument("--cities", nargs="+", default=None)
    parser.add_argument("--live", action="store_true",
                        help="Place REAL orders (CAUTION)")
    parser.add_argument("--bankroll", type=float, default=None)
    parser.add_argument("--notional", type=float, default=25.0,
                        help="Fixed notional per trade (default: $25)")
    args = parser.parse_args()

    target = (date.fromisoformat(args.target_date) if args.target_date
              else date.today() + timedelta(days=1))

    # Trading window advisory
    now_et = datetime.now(ZoneInfo("America/New_York"))
    hour_et = now_et.hour
    if hour_et < 17 or hour_et >= 21:
        print(f"  WARNING: Current time is {now_et.strftime('%I:%M %p ET')}.")
        print(f"  Recommended window: 6:00-6:30 PM ET (12z ECMWF freshest)")
        print(f"  18z ensemble is NOT available on Open-Meteo.")
        print()

    config = RemediatedConfig(
        mode=DeploymentMode.MICRO_LIVE if args.live else DeploymentMode.SHADOW,
        fixed_notional=args.notional,
    )
    if args.cities:
        config.city_whitelist = args.cities
    if args.bankroll:
        config.bankroll = args.bankroll

    run_pipeline(config, target, args.cities, live=args.live)


if __name__ == "__main__":
    main()
