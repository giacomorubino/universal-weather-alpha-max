"""Execute live orders with proper Kelly sizing.

Kelly for NO binary option:
  f* = (p*b - q) / b
  where p = estimated P(NO wins), b = yes_price/no_price, q = 1-p

Probability estimation:
  We use frac_in as a calibrated probability proxy. From the corrected backtest:
    frac_in 0.90+ -> ~94% hit rate
    frac_in 0.70-0.90 -> ~85% hit rate
    frac_in 0.50-0.70 -> ~72% hit rate
    frac_in <0.50 -> ~65% hit rate

  These are conservative estimates from the NWS-aligned corrected replay.
  Quarter-Kelly (f=0.25*f*) for safety.
"""
import sys
import math
import uuid
from pathlib import Path
from datetime import date, datetime, timedelta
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
from uwam.signals.scorer import FracInScorer
from uwam.signals.selector import CandidateSelector
from uwam.contracts.semantics import kalshi_entry_fee
from uwam.execution import (
    OrderIntent, QuoteSnapshot, ScoreSnapshot,
    OrderExecutor, ExecutionLogger,
)

ROOT = Path(__file__).resolve().parents[1]
BANKROLL = 767.35
TARGET = date.today() + timedelta(days=1)
KELLY_FRACTION = 0.25  # quarter-Kelly


def estimate_hit_rate(frac_in, yes_price):
    """Conservative hit rate estimate based on frac_in and price bucket.

    Uses the corrected backtest hit rates by frac_in bucket,
    blended with the price-bucket base rate.
    """
    # frac_in-based estimate
    if frac_in >= 0.90:
        p_frac = 0.93
    elif frac_in >= 0.70:
        p_frac = 0.85
    elif frac_in >= 0.50:
        p_frac = 0.72
    else:
        p_frac = 0.65

    # Price-bucket base rate (structural NO premium)
    if yes_price < 0.15:
        p_price = 0.93
    elif yes_price < 0.30:
        p_price = 0.82
    elif yes_price < 0.50:
        p_price = 0.64
    else:
        p_price = 0.52

    # Blend: 60% frac_in signal, 40% price structure
    return 0.6 * p_frac + 0.4 * p_price


def kelly_size(p_win, yes_price, no_price, equity, kelly_frac=0.25, max_pct=0.08):
    """Quarter-Kelly sizing for NO binary option."""
    if no_price <= 0.01 or no_price >= 0.99:
        return 0
    b = yes_price / no_price  # odds
    q = 1.0 - p_win
    f_star = (p_win * b - q) / b
    if f_star <= 0:
        return 0
    f_actual = min(kelly_frac * f_star, max_pct)
    alloc = equity * f_actual
    alloc = min(alloc, 150.0)  # hard cap per trade
    n = int(alloc / no_price)
    return max(0, n)


def main():
    now_et = datetime.now(ZoneInfo("America/New_York"))
    cycle_id = str(uuid.uuid4())[:12]

    print("=" * 72)
    print(f"  LIVE EXECUTION — frac_in V3 Remediated + Kelly Sizing")
    print(f"  Target: {TARGET} | Bankroll: ${BANKROLL:.2f}")
    print(f"  Time: {now_et.strftime('%I:%M %p ET')} | Cycle: {cycle_id}")
    print(f"  Kelly: {KELLY_FRACTION:.0%} of f* | Max 8% equity per trade")
    print("=" * 72)

    # Connect
    env = load_env(ROOT / ".env")
    pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
    env.update({k: v for k, v in pred_env.items() if k not in env})
    client = KalshiClient.from_env(env, mode="trade")

    bal = client.get_balance()
    balance_cents = bal.get("balance", 0)
    equity = balance_cents / 100.0
    print(f"\n  Confirmed balance: ${equity:.2f}")

    # Discover
    print(f"\n[1] Discovering contracts...")
    config = RemediatedConfig(
        mode=DeploymentMode.MICRO_LIVE,
        bankroll=equity,
    )
    contracts = discover_contracts(
        client, [TARGET],
        min_yes_price=config.min_yes_price,
        max_yes_price=config.max_yes_price,
    )
    contracts = [c for c in contracts if c.market_type in config.contract_types]
    contracts = [c for c in contracts if c.price_source not in ("nominal", "")]
    print(f"  {len(contracts)} B contracts across {len(set(c.city for c in contracts))} cities")

    # Score
    print(f"\n[2] Fetching ensembles + scoring...")
    scorer = FracInScorer()
    scored_pairs = []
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
            valid_count = int(np.sum(np.isfinite(members)))
            if valid_count < config.min_valid_members:
                city_members[city] = np.array([])
                continue

        members = city_members.get(city, np.array([]))
        if len(members[np.isfinite(members)] if len(members) > 0 else members) < config.min_valid_members:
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
            yes_price=contract.yes_price,
            threshold_low=contract.threshold_low,
            threshold_high=contract.threshold_high,
            is_lower_tail=contract.is_lower_tail,
            features=features,
        )
        scored_pairs.append((candidate, contract))

    # Select top-10
    selector = CandidateSelector(config)
    all_candidates = [c for c, _ in scored_pairs]
    selected = selector.select(all_candidates)
    contract_map = {c.contract_id: con for c, con in scored_pairs}

    print(f"  Scored {len(scored_pairs)} | Selected {len(selected)}")

    # Build orders with Kelly sizing
    print(f"\n[3] Kelly sizing (quarter-Kelly, max 8% equity)...")
    print(f"  {'#':>2s}  {'Ticker':<30s} {'City':<14s} {'Score':>6s} "
          f"{'YES':>5s} {'NO':>5s} {'p(NO)':>6s} {'f*':>6s} {'Cts':>4s} {'Cost':>7s} {'Fee':>5s}")
    print(f"  {'-'*105}")

    intents = []
    total_cost = 0
    total_fees = 0

    for i, c in enumerate(selected):
        con = contract_map.get(c.contract_id)
        if con is None:
            continue

        yes_price = c.yes_price
        no_price = c.no_price
        frac_in = c.features.frac_in if c.features else 0.0

        # Kelly sizing
        p_win = estimate_hit_rate(frac_in, yes_price)
        n_contracts = kelly_size(p_win, yes_price, no_price, equity)
        if n_contracts == 0:
            continue

        # Determine limit price (aggressive NO at ask)
        if con.yes_bid is not None:
            no_ask_cents = 100 - int(round(con.yes_bid * 100))
        else:
            no_ask_cents = int(round(no_price * 100))

        fee = kalshi_entry_fee(n_contracts, int(round(yes_price * 100)))
        cost = n_contracts * (no_ask_cents / 100.0)

        # f* for display
        b = yes_price / no_price if no_price > 0 else 0
        q = 1.0 - p_win
        f_star = (p_win * b - q) / b if b > 0 else 0
        f_actual = min(KELLY_FRACTION * f_star, 0.08)

        print(f"  {i+1:>2d}  {con.ticker:<30s} {c.city:<14s} {frac_in:>6.3f} "
              f"${yes_price:.2f} ${no_price:.2f} {p_win:>5.1%} {f_star:>5.3f} "
              f"{n_contracts:>4d} ${cost:>6.2f} ${fee:>4.2f}")

        total_cost += cost
        total_fees += fee

        # Build quote snapshot
        yb_cents = int(round(con.yes_bid * 100)) if con.yes_bid is not None else None
        ya_cents = int(round(con.yes_ask * 100)) if con.yes_ask is not None else None
        nb_cents = (100 - ya_cents) if ya_cents is not None else None
        na_cents = (100 - yb_cents) if yb_cents is not None else None
        spread = (na_cents - nb_cents) if (na_cents is not None and nb_cents is not None) else None

        quote = QuoteSnapshot(
            ticker=con.ticker,
            snapshot_ts_utc=datetime.now(ZoneInfo("UTC")),
            yes_bid=yb_cents, yes_ask=ya_cents,
            no_bid=nb_cents, no_ask=na_cents,
            spread_cents=spread, price_source=con.price_source,
        )
        score_snap = ScoreSnapshot(
            score=c.score, score_name=c.score_name,
            frac_in=c.features.frac_in, frac_above=c.features.frac_above,
            frac_below=c.features.frac_below, ens_mean=c.features.ens_mean,
            ens_std=c.features.ens_std, n_members=c.features.n_members,
        )
        intent = OrderIntent.create(
            cycle_id=cycle_id, ticker=con.ticker, city=c.city,
            event_date=TARGET.isoformat(), target_count=n_contracts,
            limit_price_cents=no_ask_cents, estimated_fee_dollars=fee,
            quote=quote, score=score_snap,
            strategy_name="frac_in_v3_remediated",
            strategy_version="3.0.0",
            deployment_mode="micro_live",
        )
        intents.append(intent)

    print(f"\n  Total cost: ${total_cost:.2f} | Fees: ${total_fees:.2f} | "
          f"Remaining: ${equity - total_cost - total_fees:.2f}")

    if total_cost + total_fees > equity:
        print(f"\n  ERROR: Total exceeds balance! Aborting.")
        return

    # Execute
    print(f"\n[4] Executing {len(intents)} LIVE orders...")
    exec_logger = ExecutionLogger(ROOT / "data" / "execution")
    executor = OrderExecutor(
        client=client, config=config,
        exec_logger=exec_logger, dry_run=False,
    )
    cycle = executor.execute_cycle(intents)

    print(f"\n  Results:")
    for r in cycle.results:
        intent = r.intent
        print(f"    {intent.ticker}: {r.outcome} "
              f"(cts={intent.target_count}, price={intent.limit_price_cents}c)")

    print(f"\n  Filled: {cycle.n_filled} | Rejected: {cycle.n_rejected} | "
          f"Cancelled: {cycle.n_cancelled} | Failed: {cycle.n_failed}")

    # Post-execution balance
    bal2 = client.get_balance()
    print(f"  Balance after: ${bal2.get('balance', 0) / 100:.2f}")
    print("=" * 72)


if __name__ == "__main__":
    main()
