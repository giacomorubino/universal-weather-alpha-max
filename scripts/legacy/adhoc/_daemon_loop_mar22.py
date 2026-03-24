#!/usr/bin/env python3
"""Custom daemon loop for Mar 22 — 10-second scan, 60 minutes.

TONIGHT'S OVERRIDES (one-night only):
  - frac_in >= 0.65 (not production 0.55)
  - frac_in >= 0.80: AGGRESSIVE — buy NO at ask (immediate fill)
  - 0.65 <= frac_in < 0.80: PASSIVE — post NO bid 2c BELOW NO ask
  - 10-second scan interval for 60 minutes

PRODUCTION FILTERS (unchanged from cycle.py):
  - B-only contracts
  - YES < 30c (MAX_YES_PRICE = 0.30)
  - Boston/Phoenix excluded (walk-forward)
  - bid_ask quoted only
  - MIN_VALID_MEMBERS = 30
  - Fixed $50/trade sizing
  - Daily notional cap $500
  - City notional cap $200
  - Dedup against existing positions + session fills
"""
from __future__ import annotations

import json
import logging
import signal
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-5s %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("daemon_loop")

# ── Production constants (from cycle.py) ──
ROOT = Path(__file__).resolve().parents[1]
TARGET = date(2026, 3, 22)
BANKROLL = 466.21  # post-Austin/Dallas/Washington execution balance

# Production filters — MUST match cycle.py
MAX_YES_PRICE = 0.30         # YES < 30c
MIN_YES_PRICE = 0.03         # 3c floor
CITY_EXCLUDE_WF = {"Boston", "Phoenix"}  # walk-forward exclusion
MIN_VALID_MEMBERS = 30       # ensemble quality gate
ENSEMBLE_TIMEOUT = 15.0

# Production risk caps
FIXED_NOTIONAL = 50.0        # $50/trade
MAX_PER_TRADE = 200.0
MAX_DAILY_NOTIONAL = 500.0
MAX_CITY_NOTIONAL = 200.0
MIN_BALANCE_DOLLARS = 50.0

# ── Tonight's overrides ──
MIN_FRAC_IN = 0.65           # higher bar tonight (production = 0.55)
AGGRESSIVE_FRAC_IN = 0.80    # flash opportunity threshold
PASSIVE_OFFSET_CENTS = 2     # post 2c below NO ask for passive
SCAN_INTERVAL_S = 10         # 10-second scans
TOTAL_DURATION_S = 3600      # 60 minutes
ENSEMBLE_REFRESH_S = 300     # refresh ensemble every 5 min

# ── State ──
filled_tickers: set[str] = set()
session_notional = 0.0
city_session_notional: dict[str, float] = {}
ensemble_cache: dict[str, np.ndarray] = {}
ensemble_last_fetch = 0.0
shutdown = False

# Log file
LOG_PATH = ROOT / "data" / "daemon" / "loop_mar22.jsonl"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)


def handle_signal(signum, frame):
    global shutdown
    logger.info("Signal %d — shutting down after current cycle", signum)
    shutdown = True


signal.signal(signal.SIGINT, handle_signal)
signal.signal(signal.SIGTERM, handle_signal)


def load_existing_positions(client: KalshiClient) -> set[str]:
    """Get already-held tickers to avoid duplicates."""
    held = set()
    try:
        pos = client.get_positions()
        for p in pos.get("market_positions", []):
            ticker = p.get("ticker", "")
            qty_raw = p.get("position_fp", p.get("position", "0"))
            try:
                qty = int(float(str(qty_raw)))
            except (ValueError, TypeError):
                qty = 0
            if qty != 0 and ticker:
                held.add(ticker)
    except Exception as e:
        logger.warning("Position fetch failed: %s", e)
    return held


def fetch_ensembles(force: bool = False) -> dict[str, np.ndarray]:
    """Fetch/cache ECMWF ensemble for all cities. Refresh every 5 min."""
    global ensemble_cache, ensemble_last_fetch

    now = time.time()
    if not force and ensemble_cache and (now - ensemble_last_fetch) < ENSEMBLE_REFRESH_S:
        return ensemble_cache

    logger.info("Refreshing ECMWF ensemble data...")
    for city in StationRegistry.all_cities():
        if city in CITY_EXCLUDE_WF:
            continue
        station = StationRegistry.get(city)
        if station is None:
            continue
        try:
            members = extract_member_tmax_v3(
                lat=station.lat, lon=station.lon,
                target_date=TARGET, timezone=station.tz,
                timeout=ENSEMBLE_TIMEOUT,
            )
            if members is not None:
                valid_n = int(np.sum(np.isfinite(members)))
                if valid_n >= MIN_VALID_MEMBERS:
                    ensemble_cache[city] = members
                    logger.info("  %s: %d members, mean=%.1fF, std=%.1fF",
                                city, valid_n, np.nanmean(members), np.nanstd(members))
                else:
                    logger.warning("  %s: only %d valid members (need %d)", city, valid_n, MIN_VALID_MEMBERS)
            else:
                logger.warning("  %s: no ensemble data", city)
        except Exception as e:
            logger.warning("  %s: ensemble fetch error: %s", city, e)

    ensemble_last_fetch = now
    return ensemble_cache


def scan_and_execute(client: KalshiClient, cycle_num: int) -> list[dict]:
    """One scan cycle. Returns list of execution results."""
    global session_notional, city_session_notional

    now_et = datetime.now(ZoneInfo("America/New_York"))

    # ── 1. Discover contracts (production filters) ──
    contracts = discover_contracts(
        client, [TARGET], cities=None,
        min_yes_price=MIN_YES_PRICE,
        max_yes_price=MAX_YES_PRICE,
    )
    # B-only
    contracts = [c for c in contracts if c.market_type == "B"]
    # Walk-forward city exclusion
    contracts = [c for c in contracts if c.city not in CITY_EXCLUDE_WF]
    # Quoted only
    contracts = [c for c in contracts if c.price_source == "bid_ask"]

    if not contracts:
        return []

    # ── 2. Score with cached ensemble ──
    ensembles = fetch_ensembles()
    scorer = FracInScorer()
    qualifying = []

    for contract in contracts:
        city = contract.city
        members = ensembles.get(city)
        if members is None:
            continue

        valid = members[np.isfinite(members)]
        if len(valid) < MIN_VALID_MEMBERS:
            continue

        features = compute_geometry_features(
            members, contract.threshold_low, contract.threshold_high,
            contract.market_type, contract.is_lower_tail,
        )
        if features is None:
            continue

        # ── TONIGHT'S THRESHOLD: frac_in >= 0.65 ──
        if features.frac_in < MIN_FRAC_IN:
            continue

        # Dedup: skip already-filled tickers
        if contract.ticker in filled_tickers:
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
        qualifying.append((candidate, contract))

    if not qualifying:
        return []

    # Sort by frac_in descending
    qualifying.sort(key=lambda x: x[0].score, reverse=True)

    # ── 3. Size + risk check + execute ──
    results = []
    for candidate, contract in qualifying:
        frac_in = candidate.features.frac_in
        no_price = candidate.no_price
        city = candidate.city

        # Fixed $50 sizing
        if no_price <= 0.01 or no_price >= 0.99:
            continue
        n_contracts = int(min(FIXED_NOTIONAL, MAX_PER_TRADE) / no_price)
        if n_contracts <= 0:
            continue
        notional = n_contracts * no_price

        # Daily notional cap
        if session_notional + notional > MAX_DAILY_NOTIONAL:
            logger.info("  Daily notional cap reached (%.0f + %.0f > %.0f)",
                        session_notional, notional, MAX_DAILY_NOTIONAL)
            continue

        # City notional cap
        city_used = city_session_notional.get(city, 0.0)
        if city_used + notional > MAX_CITY_NOTIONAL:
            logger.info("  City cap for %s (%.0f + %.0f > %.0f)",
                        city, city_used, notional, MAX_CITY_NOTIONAL)
            continue

        # ── Determine execution mode ──
        # Re-fetch live orderbook for fresh price
        try:
            live_market = client.get_market(contract.ticker)
            live_yes_bid = live_market.get("yes_bid_dollars")
            live_yes_ask = live_market.get("yes_ask_dollars")
        except Exception as e:
            logger.warning("  %s: market fetch failed: %s", contract.ticker, e)
            continue

        if live_yes_bid is None:
            logger.info("  %s: no live quote, skipping", contract.ticker)
            continue

        live_yes_bid_cents = int(round(float(live_yes_bid) * 100))
        no_ask_cents = 100 - live_yes_bid_cents  # NO ask = cross the spread

        if frac_in >= AGGRESSIVE_FRAC_IN:
            # ── AGGRESSIVE: immediate fill at NO ask ──
            exec_price_cents = no_ask_cents
            exec_mode = "AGGRESSIVE"
            logger.info("  >>> FLASH OPPORTUNITY: %s %s frac_in=%.3f — AGGRESSIVE @%dc",
                        contract.ticker, city, frac_in, exec_price_cents)
        else:
            # ── PASSIVE: 2c below NO ask ──
            exec_price_cents = no_ask_cents - PASSIVE_OFFSET_CENTS
            exec_mode = "PASSIVE"
            if exec_price_cents < 1:
                continue
            logger.info("  %s %s frac_in=%.3f — PASSIVE @%dc (ask=%dc, -2c)",
                        contract.ticker, city, frac_in, exec_price_cents, no_ask_cents)

        # Recalculate contract count at execution price
        exec_price_dollars = exec_price_cents / 100.0
        n_contracts = int(min(FIXED_NOTIONAL, MAX_PER_TRADE) / exec_price_dollars)
        if n_contracts <= 0:
            continue
        notional = n_contracts * exec_price_dollars
        fee = kalshi_fee(n_contracts, live_yes_bid_cents, 0.07)

        # ── EXECUTE ──
        try:
            resp = client.place_order(
                ticker=contract.ticker,
                side="no",
                action="buy",
                count=n_contracts,
                price=exec_price_cents,
                type="limit",
            )
            order_data = resp.get("order", {})
            order_id = order_data.get("order_id", "???")
            status = order_data.get("status", "unknown")
            fill_count_str = order_data.get("fill_count_fp", "0")
            fill_count = int(float(fill_count_str))

            result = {
                "ticker": contract.ticker,
                "city": city,
                "frac_in": round(frac_in, 3),
                "exec_mode": exec_mode,
                "price_cents": exec_price_cents,
                "no_ask_cents": no_ask_cents,
                "n_contracts": n_contracts,
                "fill_count": fill_count,
                "notional": round(notional, 2),
                "fee": round(fee, 2),
                "order_id": order_id,
                "status": status,
            }
            results.append(result)

            # Track
            filled_tickers.add(contract.ticker)
            session_notional += notional
            city_session_notional[city] = city_session_notional.get(city, 0.0) + notional

            print(f"  {'>>>' if exec_mode == 'AGGRESSIVE' else '   '} "
                  f"{contract.ticker:<32s} {city:<14s} "
                  f"frac_in={frac_in:.3f} {exec_mode:<10s} "
                  f"{n_contracts}x NO @{exec_price_cents}c "
                  f"(ask={no_ask_cents}c) "
                  f"status={status} fills={fill_count}")

        except Exception as e:
            logger.error("  %s: order FAILED: %s", contract.ticker, e)
            results.append({
                "ticker": contract.ticker, "city": city,
                "frac_in": round(frac_in, 3), "error": str(e),
            })

        time.sleep(0.15)  # rate limit between orders

    return results


def log_cycle(cycle_num: int, results: list[dict]):
    """Append cycle to JSONL log."""
    record = {
        "ts": datetime.now(ZoneInfo("UTC")).isoformat(),
        "cycle": cycle_num,
        "n_results": len(results),
        "session_notional": round(session_notional, 2),
        "results": results,
    }
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(record, default=str) + "\n")


def main():
    global filled_tickers

    now_et = datetime.now(ZoneInfo("America/New_York"))
    print("=" * 80)
    print("  UWAM DAEMON LOOP — Mar 22 Custom Run")
    print(f"  Time:       {now_et.strftime('%I:%M:%S %p ET')}")
    print(f"  Target:     {TARGET}")
    print(f"  Bankroll:   ${BANKROLL:.2f}")
    print(f"  Duration:   60 minutes ({SCAN_INTERVAL_S}s intervals)")
    print(f"  frac_in:    >= {MIN_FRAC_IN} (production=0.55, tonight=0.65)")
    print(f"  Aggressive: frac_in >= {AGGRESSIVE_FRAC_IN} (immediate at ask)")
    print(f"  Passive:    frac_in < {AGGRESSIVE_FRAC_IN} (2c below ask)")
    print(f"  Excluded:   {CITY_EXCLUDE_WF}")
    print(f"  Sizing:     ${FIXED_NOTIONAL}/trade, B-only, YES<{MAX_YES_PRICE*100:.0f}c")
    print("=" * 80)
    print()

    # ── Connect with TRADING keys ──
    env = load_env(ROOT / ".env")
    pred_env_path = Path("/mnt/c/Users/giaco/projects/predmarket/.env")
    if pred_env_path.exists():
        env.update({k: v for k, v in load_env(pred_env_path).items() if k not in env})
    client = KalshiClient.from_env(env, mode="trade")

    # Check balance
    bal = client.get_balance()
    balance_cents = bal.get("balance", 0)
    balance_dollars = balance_cents / 100.0
    print(f"  Connected (TRADE mode) — balance: ${balance_dollars:.2f}")
    if balance_dollars < MIN_BALANCE_DOLLARS:
        print(f"  ERROR: Balance ${balance_dollars:.2f} < ${MIN_BALANCE_DOLLARS}. Aborting.")
        return

    # Load existing positions for dedup
    existing = load_existing_positions(client)
    filled_tickers.update(existing)
    print(f"  Existing positions: {len(existing)} tickers (will not re-order)")
    if existing:
        for t in sorted(existing):
            print(f"    {t}")
    print()

    # Initial ensemble fetch
    fetch_ensembles(force=True)
    print()

    # ── Main loop ──
    start_time = time.time()
    end_time = start_time + TOTAL_DURATION_S
    cycle_num = 0

    while not shutdown and time.time() < end_time:
        cycle_num += 1
        elapsed = time.time() - start_time
        remaining = max(0, end_time - time.time())
        now_et = datetime.now(ZoneInfo("America/New_York"))

        print(f"\n--- Cycle #{cycle_num} | {now_et.strftime('%H:%M:%S ET')} | "
              f"elapsed={elapsed/60:.1f}m | remaining={remaining/60:.1f}m | "
              f"session_notional=${session_notional:.2f} ---")

        try:
            results = scan_and_execute(client, cycle_num)
            if results:
                log_cycle(cycle_num, results)
                for r in results:
                    if "error" in r:
                        print(f"  FAILED: {r['ticker']} — {r['error']}")
            else:
                logger.info("  No new signals this cycle")
        except Exception as e:
            logger.error("Cycle %d crashed: %s", cycle_num, e, exc_info=True)

        # Wait for next scan (interruptible)
        wait_end = time.time() + SCAN_INTERVAL_S
        while time.time() < wait_end and not shutdown and time.time() < end_time:
            time.sleep(0.5)

    # ── Final summary ──
    print()
    print("=" * 80)
    print("  SESSION COMPLETE")
    print("=" * 80)
    print(f"  Cycles run:        {cycle_num}")
    print(f"  Session notional:  ${session_notional:.2f}")
    print(f"  Tickers filled:    {len(filled_tickers - existing)}")
    if filled_tickers - existing:
        for t in sorted(filled_tickers - existing):
            print(f"    {t}")
    print(f"  City breakdown:")
    for city, n in sorted(city_session_notional.items(), key=lambda x: -x[1]):
        print(f"    {city:<20s} ${n:.2f}")

    # Final balance
    try:
        final = client.get_balance()
        print(f"  Final balance:     ${final.get('balance', 0) / 100:.2f}")
    except Exception:
        pass
    print("=" * 80)


if __name__ == "__main__":
    main()
