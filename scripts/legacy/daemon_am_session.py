#!/usr/bin/env python3
import sys
sys.stdout.reconfigure(line_buffering=True)
"""AM trading session — 00z ECMWF window.

Waits for fresh 00z data, then runs the daemon signal every 2.5 minutes
for 60 minutes. Executes trades automatically.

Disagreement policy: ECMWF-biased.
  - Only veto on extreme disagreement (R > 2.0 AND spread > 6°F)
  - Moderate disagreement (R 1.0-2.0): allow with caution log
  - Low disagreement: full go

Execution tiers:
  - frac_in >= 0.70: IMMEDIATE at live ask (cross spread)
  - frac_in 0.55-0.70: passive bid 1c below ask
  - frac_in < 0.55: no trade

Usage (WSL):
    python scripts/daemon_am_session.py --bankroll 612 --live
    python scripts/daemon_am_session.py --bankroll 612          # dry run (default)
"""
import sys
import time
import argparse
import uuid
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
from uwam.stations.registry import StationRegistry
from uwam.risk.sizing import kalshi_fee
from uwam.premium.fetcher import fetch_multi_model
from uwam.premium.disagreement import compute_disagreement

ROOT = Path(__file__).resolve().parents[1]
ET = ZoneInfo("America/New_York")
UTC = ZoneInfo("UTC")

# ── Production constants ──
CITY_EXCLUDE = {"Boston", "Phoenix"}
MIN_FRAC_IN = 0.55
STRONG_FRAC_IN = 0.70
MAX_YES_PRICE = 0.30
MIN_YES_PRICE = 0.03
FIXED_NOTIONAL = 50.0
MIN_VALID_MEMBERS = 30
MAX_DAILY_NOTIONAL = 500.0
MAX_CITY_NOTIONAL = 200.0

# ── ECMWF-biased disagreement thresholds ──
# Only veto on extreme disagreement (like Miami R=3.1 / LV R=2.14)
# Moderate disagreement is logged but allowed
VETO_R_THRESHOLD = 2.0           # higher than default 1.5
VETO_SPREAD_THRESHOLD = 6.0     # higher than default 4.0 — need BOTH to veto
CAUTION_R_THRESHOLD = 1.0       # log caution but allow

# ── Session config ──
SCAN_INTERVAL_S = 150   # 2.5 minutes
SESSION_DURATION_S = 3600  # 60 minutes
TARGET_DATE = date(2026, 3, 23)


def check_data_freshness(station, target):
    """Check if 00z data is available by comparing with known state."""
    members = extract_member_tmax_v3(
        lat=station.lat, lon=station.lon,
        target_date=target, timezone=station.tz,
        timeout=20,
    )
    if members is None:
        return None, False
    valid = members[np.isfinite(members)]
    if len(valid) < MIN_VALID_MEMBERS:
        return None, False
    return members, True


def ecmwf_biased_veto(multi_result, ticker, lo, hi):
    """ECMWF-biased disagreement check.

    Only vetoes on extreme disagreement where BOTH:
      - R > 2.0 (between-model variance dominates)
      - Model mean spread > 6°F

    Returns (should_veto, caution, reason)
    """
    if multi_result is None or multi_result.n_models_ok < 2:
        return False, False, "insufficient_models"

    disagree = compute_disagreement(multi_result, ticker, lo, hi)

    if not np.isfinite(disagree.R):
        return False, False, "no_R"

    spread = disagree.max_min_spread if np.isfinite(disagree.max_min_spread) else 0
    R = disagree.R

    # Extreme: veto only when BOTH thresholds exceeded
    if R > VETO_R_THRESHOLD and spread > VETO_SPREAD_THRESHOLD:
        return True, False, "extreme_disagree: R={:.2f} spread={:.1f}F".format(R, spread)

    # Caution: log but allow
    if R > CAUTION_R_THRESHOLD or spread > 4.0:
        return False, True, "caution: R={:.2f} spread={:.1f}F".format(R, spread)

    return False, False, "clear: R={:.2f} spread={:.1f}F".format(R, spread)


def run_cycle(client, cycle_num, session_notional, city_notional, held_set,
              executed_this_session, dry_run, persistent_multi):
    """Run one signal cycle.

    persistent_multi: dict[str, MultiModelResult] — persists across cycles
    so disagreement data from cycle 1 is reused when not re-fetched.
    """
    now_et = datetime.now(ET)
    print("\n" + "─" * 90)
    print("  CYCLE #{} | {} | session_notional=${:.2f}".format(
        cycle_num, now_et.strftime("%I:%M:%S %p ET"), session_notional))
    print("─" * 90)

    # Discover
    contracts = discover_contracts(
        client, [TARGET_DATE], cities=None,
        min_yes_price=MIN_YES_PRICE, max_yes_price=MAX_YES_PRICE,
    )
    contracts = [c for c in contracts if c.market_type == "B"
                 and c.city not in CITY_EXCLUDE
                 and c.price_source == "bid_ask"]

    if not contracts:
        print("  No contracts found")
        return session_notional, city_notional

    # Fetch ECMWF ensemble per city (cached within cycle)
    city_members = {}
    city_multi = persistent_multi  # use persistent cache

    for contract in contracts:
        city = contract.city
        if city in city_members:
            continue
        station = StationRegistry.get(city)
        if not station:
            city_members[city] = None
            continue

        members = extract_member_tmax_v3(
            lat=station.lat, lon=station.lon,
            target_date=TARGET_DATE, timezone=station.tz,
            timeout=20,
        )
        city_members[city] = members

        # Multi-model for disagreement (every 3rd cycle or first)
        # Results persist across cycles so vetoes are never lost
        if cycle_num == 1 or cycle_num % 3 == 0:
            multi = fetch_multi_model(
                city=city, lat=station.lat, lon=station.lon,
                target_date=TARGET_DATE, timezone=station.tz,
                model_ids=["ecmwf_ifs025", "gfs025", "icon_seamless", "gem_global"],
                delay_between=1.0,
            )
            city_multi[city] = multi
        time.sleep(0.3)

    # Score all contracts
    signals = []
    for contract in contracts:
        city = contract.city
        members = city_members.get(city)
        if members is None:
            continue
        valid = members[np.isfinite(members)]
        if len(valid) < MIN_VALID_MEMBERS:
            continue

        features = compute_geometry_features(
            members, contract.threshold_low, contract.threshold_high,
            contract.market_type, contract.is_lower_tail,
        )
        if features is None or features.frac_in < MIN_FRAC_IN:
            continue

        # Skip already held or executed this session
        if contract.ticker in held_set or contract.ticker in executed_this_session:
            print("  {} SKIP (already held/executed)".format(contract.ticker))
            continue

        # Disagreement check (ECMWF-biased)
        multi = city_multi.get(city)
        veto, caution, reason = ecmwf_biased_veto(
            multi, contract.ticker,
            contract.threshold_low, contract.threshold_high,
        )

        if veto:
            print("  {} VETOED — {}".format(contract.ticker, reason))
            continue

        # Risk checks
        no_price = 1.0 - (contract.yes_bid or contract.yes_price)
        n = int(FIXED_NOTIONAL / no_price) if no_price > 0.01 else 0
        if n <= 0:
            continue
        notional = n * no_price

        if session_notional + notional > MAX_DAILY_NOTIONAL:
            print("  {} SKIP daily notional cap".format(contract.ticker))
            continue
        city_used = city_notional.get(city, 0.0)
        if city_used + notional > MAX_CITY_NOTIONAL:
            print("  {} SKIP city notional cap ({})".format(contract.ticker, city))
            continue

        # Determine execution mode
        if features.frac_in >= STRONG_FRAC_IN:
            # Strong signal: cross spread (buy at ask)
            no_ask = int(round((1.0 - (contract.yes_bid or contract.yes_price)) * 100))
            exec_price = no_ask
            exec_mode = "IMMEDIATE"
        else:
            # Standard signal: bid 1c below ask
            no_ask = int(round((1.0 - (contract.yes_bid or contract.yes_price)) * 100))
            exec_price = no_ask - 1
            exec_mode = "PASSIVE"

        fee = kalshi_fee(n, int(round(contract.yes_price * 100)), 0.07)
        caution_str = " [CAUTION: {}]".format(reason) if caution else ""

        print("  {} {} frac_in={:.3f} | {}x NO @{}c = ${:.2f} | {} {}{}".format(
            contract.ticker, city, features.frac_in,
            n, exec_price, n * exec_price / 100,
            exec_mode, "YES=${:.2f}".format(contract.yes_price), caution_str))

        if dry_run:
            print("    [DRY RUN] would execute")
        else:
            # EXECUTE
            result = client.place_order(
                ticker=contract.ticker,
                side="no", action="buy",
                count=n, price=exec_price,
                type="limit",
                client_order_id=str(uuid.uuid4()),
            )
            order = result.get("order", {})
            status = order.get("status", "?")
            filled = order.get("fill_count_fp", "0")
            print("    EXECUTED: status={} fill={} id={}".format(
                status, filled, order.get("order_id", "?")[:12]))

            executed_this_session.add(contract.ticker)
            session_notional += notional
            city_notional[city] = city_notional.get(city, 0.0) + notional

    return session_notional, city_notional


def main():
    parser = argparse.ArgumentParser(description="AM trading session")
    parser.add_argument("--bankroll", type=float, default=612)
    parser.add_argument("--live", action="store_true", help="Execute real orders")
    parser.add_argument("--no-wait", action="store_true", help="Skip waiting for 00z")
    parser.add_argument("--confirm", action="store_true", help="Skip interactive confirm")
    args = parser.parse_args()

    dry_run = not args.live
    mode_str = "DRY RUN" if dry_run else "LIVE"

    env = load_env(ROOT / ".env")
    pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
    env.update({k: v for k, v in pred_env.items() if k not in env})
    client = KalshiClient.from_env(env, mode="trade")

    bal = client.get_balance()
    balance = bal.get("balance", 0) / 100

    print("=" * 90)
    print("  UWAM AM TRADING SESSION")
    print("  Mode:     {}".format(mode_str))
    print("  Target:   {} (Mar 23 contracts)".format(TARGET_DATE))
    print("  Balance:  ${:.2f}".format(balance))
    print("  Duration: {} min, scan every {:.1f} min".format(
        SESSION_DURATION_S // 60, SCAN_INTERVAL_S / 60))
    print("  Thresholds: strong >= {:.2f} (immediate), standard >= {:.2f} (passive)".format(
        STRONG_FRAC_IN, MIN_FRAC_IN))
    print("  Disagreement: ECMWF-biased (veto only R>{:.1f} AND spread>{:.0f}F)".format(
        VETO_R_THRESHOLD, VETO_SPREAD_THRESHOLD))
    print("=" * 90)

    if args.live and not args.confirm:
        print()
        print("  *** LIVE MODE — REAL ORDERS WILL BE PLACED ***")
        confirm = input("  Type 'CONFIRM' to proceed: ")
        if confirm.strip() != "CONFIRM":
            print("  Aborted.")
            return
    elif args.live and args.confirm:
        print()
        print("  *** LIVE MODE — AUTO-CONFIRMED ***")

    # Get existing positions
    resp = client.get_positions()
    held_set = set()
    for p in resp.get("market_positions", []):
        ticker = p.get("ticker", "")
        qty = int(float(str(p.get("position_fp", "0"))))
        if qty != 0:
            held_set.add(ticker)
            print("  HELD: {} qty={}".format(ticker, qty))

    # Wait for 00z data
    if not args.no_wait:
        print("\n  Waiting for 00z ECMWF data (available ~1:30 AM ET)...")
        ref_station = StationRegistry.get("Austin")
        while True:
            now_et = datetime.now(ET)
            members, fresh = check_data_freshness(ref_station, TARGET_DATE)
            if fresh:
                mean = float(np.mean(members[np.isfinite(members)]))
                print("  00z data available! Austin mean={:.1f}F at {}".format(
                    mean, now_et.strftime("%I:%M:%S %p ET")))
                break
            print("  {} — not yet available, checking in 60s...".format(
                now_et.strftime("%I:%M:%S %p ET")))
            time.sleep(60)
    else:
        print("\n  Skipping 00z wait (--no-wait)")

    # Run session
    session_start = time.time()
    session_notional = 0.0
    city_notional = {}
    executed_this_session = set()
    persistent_multi = {}  # persists disagreement data across cycles
    cycle_num = 0

    while time.time() - session_start < SESSION_DURATION_S:
        cycle_num += 1
        try:
            session_notional, city_notional = run_cycle(
                client, cycle_num, session_notional, city_notional,
                held_set, executed_this_session, dry_run, persistent_multi,
            )
        except Exception as e:
            print("  CYCLE ERROR: {}".format(e))

        elapsed = time.time() - session_start
        remaining = SESSION_DURATION_S - elapsed
        if remaining <= 0:
            break

        wait = min(SCAN_INTERVAL_S, remaining)
        print("\n  Next scan in {:.0f}s ({:.0f} min remaining in session)".format(
            wait, remaining / 60))
        time.sleep(wait)

    # Session summary
    bal2 = client.get_balance()
    print("\n" + "=" * 90)
    print("  SESSION COMPLETE")
    print("  Cycles: {}".format(cycle_num))
    print("  Trades executed: {}".format(len(executed_this_session)))
    print("  Session notional: ${:.2f}".format(session_notional))
    print("  Balance: ${:.2f} → ${:.2f}".format(balance, bal2.get("balance", 0) / 100))
    print("=" * 90)


if __name__ == "__main__":
    main()
