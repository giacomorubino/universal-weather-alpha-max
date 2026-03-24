#!/usr/bin/env python3
"""UWAM Daemon overnight run — 3-phase execution for Mar 22 contracts.

PHASE 1: Now → 4:00 AM ET
  - Scan every 5 minutes
  - frac_in >= 0.60
  - Passive: bid 2c below NO ask (frac_in < 0.80)
  - Aggressive: at NO ask (frac_in >= 0.80)

PHASE 2: 4:00 AM ET — Position Health Check (IMMEDIATE)
  - Wait for fresh 00z ECMWF data (polls until ensemble updates)
  - Re-score ALL existing Mar 22 positions
  - EXIT any position where frac_in has deteriorated below 0.55
  - Exit at live market price (aggressive, regardless of P&L)

PHASE 3: After Phase 2 → 90 minutes
  - Scan every 15 seconds
  - frac_in >= 0.55 (production threshold)
  - Passive 1-2c below NO ask (frac_in < 0.70)
  - Aggressive at NO ask (frac_in >= 0.70)

PRODUCTION FILTERS (enforced in ALL phases — from cycle.py):
  ✓ B-only contracts
  ✓ YES < 30c (MAX_YES_PRICE = 0.30)
  ✓ Boston/Phoenix excluded (walk-forward)
  ✓ bid_ask quoted only
  ✓ MIN_VALID_MEMBERS = 30
  ✓ Fixed $50/trade sizing
  ✓ Daily notional cap $500
  ✓ City notional cap $200
  ✓ Dedup against existing positions + session fills
  ✓ Quote drift guard 2c
"""
from __future__ import annotations

import json
import logging
import signal as signal_mod
import sys
import time
import traceback
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient
from uwam.data.market_discovery import discover_contracts, parse_ticker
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
logger = logging.getLogger("daemon_overnight")

# ── Production constants (from cycle.py — verified against source) ──
ROOT = Path(__file__).resolve().parents[1]
TARGET = date(2026, 3, 22)
ET = ZoneInfo("America/New_York")

# Production filters
MAX_YES_PRICE = 0.30
MIN_YES_PRICE = 0.03
CITY_EXCLUDE_WF = {"Boston", "Phoenix"}
MIN_VALID_MEMBERS = 30
ENSEMBLE_TIMEOUT = 15.0
QUOTE_DRIFT_MAX_CENTS = 2

# Production risk caps
FIXED_NOTIONAL = 50.0
MAX_PER_TRADE = 200.0
MAX_DAILY_NOTIONAL = 500.0
MAX_CITY_NOTIONAL = 200.0
MIN_BALANCE_DOLLARS = 50.0

# ── Ensemble cache ──
ensemble_cache: dict[str, np.ndarray] = {}
ensemble_last_fetch = 0.0
ENSEMBLE_REFRESH_S = 300  # 5 min default

# ── Session tracking ──
filled_tickers: set[str] = set()
session_notional = 0.0
city_session_notional: dict[str, float] = {}
shutdown = False

# Log file
LOG_PATH = ROOT / "data" / "daemon" / "overnight_mar22.jsonl"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)


def handle_signal(signum, frame):
    global shutdown
    logger.info("Signal %d — shutting down after current cycle", signum)
    shutdown = True


signal_mod.signal(signal_mod.SIGINT, handle_signal)
signal_mod.signal(signal_mod.SIGTERM, handle_signal)


def now_et() -> datetime:
    return datetime.now(ET)


# ══════════════════════════════════════════════════════════════════════
#  API HELPERS
# ══════════════════════════════════════════════════════════════════════

def connect_trading() -> KalshiClient:
    """Connect with TRADING keys."""
    env = load_env(ROOT / ".env")
    pred_env_path = Path("/mnt/c/Users/giaco/projects/predmarket/.env")
    if pred_env_path.exists():
        pred_env = load_env(pred_env_path)
        env.update({k: v for k, v in pred_env.items() if k not in env})
    return KalshiClient.from_env(env, mode="trade")


def get_balance_dollars(client: KalshiClient) -> float:
    bal = client.get_balance()
    return bal.get("balance", 0) / 100.0


def get_existing_positions(client: KalshiClient) -> dict[str, dict]:
    """Get Mar 22 positions. Returns {ticker: {qty, side, ...}}."""
    positions = {}
    try:
        resp = client.get_positions()
        for p in resp.get("market_positions", []):
            ticker = p.get("ticker", "")
            qty_raw = p.get("position_fp", p.get("position", "0"))
            try:
                qty = int(float(str(qty_raw)))
            except (ValueError, TypeError):
                qty = 0
            if qty == 0 or not ticker:
                continue
            # Filter to Mar 22 only
            parsed = parse_ticker(ticker)
            if parsed and parsed["event_date"] == TARGET:
                positions[ticker] = {
                    "qty": qty,
                    "side": "no" if qty < 0 else "yes",
                    "abs_qty": abs(qty),
                    "raw": p,
                }
    except Exception as e:
        logger.error("POSITION FETCH FAILED: %s", e)
    return positions


def verify_api_working(client: KalshiClient) -> bool:
    """Verify API is functional — balance + positions must return data."""
    try:
        bal = get_balance_dollars(client)
        if bal <= 0:
            logger.error("API CHECK FAILED: balance is $%.2f (should be positive)", bal)
            return False
        logger.info("API CHECK: balance = $%.2f ✓", bal)
    except Exception as e:
        logger.error("API CHECK FAILED: balance call error: %s", e)
        return False

    try:
        positions = get_existing_positions(client)
        if not positions:
            # We KNOW we have positions — if empty, API is broken
            logger.error("API CHECK FAILED: get_positions returned EMPTY but we have Mar 22 positions!")
            logger.error("  Attempting raw position fetch for debug...")
            try:
                raw = client.get_positions()
                logger.error("  Raw response: %s", json.dumps(raw, default=str)[:500])
            except Exception as e2:
                logger.error("  Raw fetch also failed: %s", e2)
            return False
        logger.info("API CHECK: %d Mar 22 positions found ✓", len(positions))
        for t, info in positions.items():
            logger.info("  %s: qty=%d (%s)", t, info["abs_qty"], info["side"])
        return True
    except Exception as e:
        logger.error("API CHECK FAILED: position call error: %s", e)
        return False


# ══════════════════════════════════════════════════════════════════════
#  ENSEMBLE FETCH
# ══════════════════════════════════════════════════════════════════════

def fetch_ensembles(force: bool = False, refresh_interval: float = ENSEMBLE_REFRESH_S) -> dict[str, np.ndarray]:
    """Fetch/cache ECMWF ensemble for all non-excluded cities."""
    global ensemble_cache, ensemble_last_fetch

    now = time.time()
    if not force and ensemble_cache and (now - ensemble_last_fetch) < refresh_interval:
        return ensemble_cache

    logger.info("Fetching ECMWF ensemble data (force=%s)...", force)
    new_cache: dict[str, np.ndarray] = {}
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
                    new_cache[city] = members
                    logger.info("  %s: %d members, mean=%.1fF, std=%.1fF",
                                city, valid_n, np.nanmean(members), np.nanstd(members))
                else:
                    logger.warning("  %s: only %d valid members (need %d)", city, valid_n, MIN_VALID_MEMBERS)
            else:
                logger.warning("  %s: no ensemble data", city)
        except Exception as e:
            logger.warning("  %s: ensemble fetch error: %s", city, e)

    if new_cache:
        ensemble_cache = new_cache
        ensemble_last_fetch = now
    return ensemble_cache


def compute_frac_in_for_ticker(ticker: str, ensembles: dict[str, np.ndarray]) -> tuple[float | None, str]:
    """Compute frac_in for a specific ticker using cached ensemble data.

    Returns (frac_in, city) or (None, city) if can't compute.
    """
    parsed = parse_ticker(ticker)
    if parsed is None:
        return None, ""

    # Reverse-lookup city from series
    series_map = StationRegistry.series_to_city()
    city = series_map.get(parsed["series"], "")
    if not city:
        return None, ""

    members = ensembles.get(city)
    if members is None:
        return None, city

    valid = members[np.isfinite(members)]
    if len(valid) < MIN_VALID_MEMBERS:
        return None, city

    features = compute_geometry_features(
        members, parsed["threshold_low"], parsed["threshold_high"],
        parsed["market_type"], False,
    )
    if features is None:
        return None, city

    return features.frac_in, city


# ══════════════════════════════════════════════════════════════════════
#  POSITION HEALTH CHECK (Phase 2)
# ══════════════════════════════════════════════════════════════════════

def check_and_exit_deteriorated(client: KalshiClient, ensembles: dict[str, np.ndarray],
                                  exit_threshold: float = 0.55) -> list[dict]:
    """Check all existing Mar 22 positions. Exit any where frac_in < threshold.

    Args:
        client: Trading client
        ensembles: Fresh ensemble data
        exit_threshold: frac_in below this → immediate exit

    Returns:
        List of exit results
    """
    positions = get_existing_positions(client)
    if not positions:
        logger.error("NO POSITIONS FOUND — this is unexpected, we should have Mar 22 positions!")
        return []

    print("\n" + "=" * 80)
    print("  POSITION HEALTH CHECK — Mar 22")
    print(f"  Exit threshold: frac_in < {exit_threshold}")
    print("=" * 80)

    results = []
    for ticker, pos_info in positions.items():
        frac_in, city = compute_frac_in_for_ticker(ticker, ensembles)
        abs_qty = pos_info["abs_qty"]

        if frac_in is None:
            print(f"  ⚠ {ticker:<32s} {city:<14s} — CANNOT COMPUTE frac_in (no ensemble)")
            continue

        status = "OK" if frac_in >= exit_threshold else "DETERIORATED — EXITING"
        print(f"  {'>>>' if frac_in < exit_threshold else '   '} "
              f"{ticker:<32s} {city:<14s} frac_in={frac_in:.3f} qty={abs_qty} — {status}")

        if frac_in < exit_threshold:
            # EXIT: sell NO at live bid (aggressive exit)
            try:
                market = client.get_market(ticker)
                # To exit a NO position, we sell NO. NO bid = market's no_bid_dollars.
                # But for aggressive exit we can cross the spread: sell NO at NO bid
                no_bid_raw = market.get("no_bid_dollars")
                if no_bid_raw is None:
                    # Fallback: compute from yes ask
                    yes_ask_raw = market.get("yes_ask_dollars")
                    if yes_ask_raw:
                        no_bid_cents = 100 - int(round(float(yes_ask_raw) * 100))
                    else:
                        print(f"      ERROR: no live quote for {ticker}, cannot exit!")
                        results.append({"ticker": ticker, "city": city, "frac_in": frac_in,
                                        "action": "EXIT_FAILED", "reason": "no_quote"})
                        continue
                else:
                    no_bid_cents = int(round(float(no_bid_raw) * 100))

                if no_bid_cents <= 0:
                    print(f"      ERROR: NO bid is {no_bid_cents}c, cannot exit!")
                    results.append({"ticker": ticker, "city": city, "frac_in": frac_in,
                                    "action": "EXIT_FAILED", "reason": "no_bid_zero"})
                    continue

                print(f"      SELLING {abs_qty}x NO @{no_bid_cents}c (aggressive exit)")
                resp = client.place_order(
                    ticker=ticker,
                    side="no",
                    action="sell",
                    count=abs_qty,
                    price=no_bid_cents,
                    type="limit",
                )
                order_data = resp.get("order", {})
                order_id = order_data.get("order_id", "???")
                status_str = order_data.get("status", "unknown")
                fill_count = int(float(order_data.get("fill_count_fp", "0")))

                result = {
                    "ticker": ticker, "city": city, "frac_in": round(frac_in, 3),
                    "action": "EXITED", "qty": abs_qty, "exit_price_cents": no_bid_cents,
                    "order_id": order_id, "status": status_str, "fills": fill_count,
                }
                results.append(result)
                print(f"      → order_id={order_id} status={status_str} fills={fill_count}")

            except Exception as e:
                print(f"      ERROR: exit failed: {e}")
                results.append({"ticker": ticker, "city": city, "frac_in": round(frac_in, 3),
                                "action": "EXIT_FAILED", "error": str(e)})
        else:
            results.append({"ticker": ticker, "city": city, "frac_in": round(frac_in, 3),
                            "action": "HOLD", "qty": abs_qty})

    print("=" * 80)
    return results


# ══════════════════════════════════════════════════════════════════════
#  SIGNAL SCAN + EXECUTE
# ══════════════════════════════════════════════════════════════════════

def scan_and_execute(
    client: KalshiClient,
    cycle_num: int,
    min_frac_in: float,
    passive_offset_cents: int,
    aggressive_threshold: float,
    phase_name: str,
) -> list[dict]:
    """One scan cycle with configurable thresholds.

    Args:
        client: Trading client
        cycle_num: Cycle number for logging
        min_frac_in: Minimum frac_in to take a trade
        passive_offset_cents: Cents below NO ask for passive orders
        aggressive_threshold: frac_in >= this → aggressive at ask
        phase_name: "P1" or "P3" for logging
    """
    global session_notional, city_session_notional

    # ── 1. Discover contracts (production filters) ──
    contracts = discover_contracts(
        client, [TARGET], cities=None,
        min_yes_price=MIN_YES_PRICE,
        max_yes_price=MAX_YES_PRICE,
    )
    # B-only
    contracts = [c for c in contracts if c.market_type == "B"]
    # Walk-forward city exclusion: Boston, Phoenix
    contracts = [c for c in contracts if c.city not in CITY_EXCLUDE_WF]
    # Quoted only (bid_ask)
    contracts = [c for c in contracts if c.price_source == "bid_ask"]

    if not contracts:
        return []

    # ── 2. Score with ensemble ──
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

        # Minimum frac_in threshold (phase-dependent)
        if features.frac_in < min_frac_in:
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

        # Re-fetch live orderbook for fresh price
        try:
            live_market = client.get_market(contract.ticker)
            live_yes_bid_raw = live_market.get("yes_bid_dollars")
            live_yes_ask_raw = live_market.get("yes_ask_dollars")
        except Exception as e:
            logger.warning("  %s: market fetch failed: %s", contract.ticker, e)
            continue

        if live_yes_bid_raw is None:
            logger.info("  %s: no live YES bid, skipping", contract.ticker)
            continue

        live_yes_bid_cents = int(round(float(live_yes_bid_raw) * 100))
        no_ask_cents = 100 - live_yes_bid_cents  # NO ask = 100 - YES bid

        # Quote drift guard (production: 2c max)
        orig_yes_bid_cents = int(round(contract.yes_bid * 100)) if contract.yes_bid else None
        if orig_yes_bid_cents is not None:
            drift = abs(live_yes_bid_cents - orig_yes_bid_cents)
            if drift > QUOTE_DRIFT_MAX_CENTS:
                logger.info("  %s: quote drift %dc > %dc, skipping",
                            contract.ticker, drift, QUOTE_DRIFT_MAX_CENTS)
                continue

        # Determine execution mode
        if frac_in >= aggressive_threshold:
            exec_price_cents = no_ask_cents
            exec_mode = "AGGRESSIVE"
        else:
            exec_price_cents = no_ask_cents - passive_offset_cents
            exec_mode = "PASSIVE"
            if exec_price_cents < 1:
                continue

        # Size at execution price
        exec_price_dollars = exec_price_cents / 100.0
        n_contracts = int(min(FIXED_NOTIONAL, MAX_PER_TRADE) / exec_price_dollars)
        if n_contracts <= 0:
            continue
        notional = n_contracts * exec_price_dollars

        # Daily notional cap
        if session_notional + notional > MAX_DAILY_NOTIONAL:
            logger.info("  Daily notional cap (%.0f + %.0f > %.0f)",
                        session_notional, notional, MAX_DAILY_NOTIONAL)
            continue

        # City notional cap
        city_used = city_session_notional.get(city, 0.0)
        if city_used + notional > MAX_CITY_NOTIONAL:
            logger.info("  City cap for %s (%.0f + %.0f > %.0f)",
                        city, city_used, notional, MAX_CITY_NOTIONAL)
            continue

        # ── Execute ──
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
            fill_count = int(float(order_data.get("fill_count_fp", "0")))

            result = {
                "phase": phase_name,
                "ticker": contract.ticker,
                "city": city,
                "frac_in": round(frac_in, 3),
                "exec_mode": exec_mode,
                "price_cents": exec_price_cents,
                "no_ask_cents": no_ask_cents,
                "n_contracts": n_contracts,
                "fill_count": fill_count,
                "notional": round(notional, 2),
                "order_id": order_id,
                "status": status,
            }
            results.append(result)

            filled_tickers.add(contract.ticker)
            session_notional += notional
            city_session_notional[city] = city_session_notional.get(city, 0.0) + notional

            marker = ">>>" if exec_mode == "AGGRESSIVE" else "   "
            print(f"  {marker} [{phase_name}] "
                  f"{contract.ticker:<32s} {city:<14s} "
                  f"frac_in={frac_in:.3f} {exec_mode:<10s} "
                  f"{n_contracts}x NO @{exec_price_cents}c "
                  f"(ask={no_ask_cents}c) "
                  f"status={status} fills={fill_count}")

        except Exception as e:
            logger.error("  %s: order FAILED: %s", contract.ticker, e)
            results.append({"ticker": contract.ticker, "city": city,
                            "frac_in": round(frac_in, 3), "error": str(e)})

        time.sleep(0.15)

    return results


def log_event(event_type: str, data: dict):
    """Append to JSONL log."""
    record = {
        "ts": datetime.now(ZoneInfo("UTC")).isoformat(),
        "event": event_type,
        "session_notional": round(session_notional, 2),
        **data,
    }
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(record, default=str) + "\n")


# ══════════════════════════════════════════════════════════════════════
#  MAIN LOOP
# ══════════════════════════════════════════════════════════════════════

def wait_for_fresh_ensemble(old_cache: dict[str, np.ndarray], max_wait_min: int = 60) -> dict[str, np.ndarray]:
    """Poll until ensemble data changes (00z update)."""
    logger.info("Waiting for fresh 00z ECMWF data (checking every 60s, max %d min)...", max_wait_min)

    # Pick a reference city to detect change
    ref_city = "NYC"
    old_mean = float(np.nanmean(old_cache[ref_city])) if ref_city in old_cache else None

    deadline = time.time() + max_wait_min * 60
    attempt = 0
    while time.time() < deadline and not shutdown:
        attempt += 1
        time.sleep(60)
        new_ens = fetch_ensembles(force=True, refresh_interval=0)

        if ref_city in new_ens:
            new_mean = float(np.nanmean(new_ens[ref_city]))
            if old_mean is not None and abs(new_mean - old_mean) > 0.05:
                logger.info("Fresh data detected! %s mean: %.2f → %.2f (attempt %d)",
                            ref_city, old_mean, new_mean, attempt)
                return new_ens
            else:
                logger.info("  Attempt %d: no change yet (mean=%.2f)", attempt, new_mean)
        else:
            logger.info("  Attempt %d: %s not in cache", attempt, ref_city)

    logger.warning("Max wait exceeded — proceeding with current data")
    return fetch_ensembles(force=True, refresh_interval=0)


def run_scan_loop(
    client: KalshiClient,
    duration_s: float,
    interval_s: float,
    min_frac_in: float,
    passive_offset_cents: int,
    aggressive_threshold: float,
    phase_name: str,
    ensemble_refresh_s: float = 300.0,
):
    """Generic scan loop for Phase 1 and Phase 3."""
    global ENSEMBLE_REFRESH_S
    ENSEMBLE_REFRESH_S = ensemble_refresh_s

    start_time = time.time()
    end_time = start_time + duration_s
    cycle_num = 0

    while not shutdown and time.time() < end_time:
        cycle_num += 1
        elapsed = time.time() - start_time
        remaining = max(0, end_time - time.time())
        t = now_et()

        print(f"\n--- [{phase_name}] Cycle #{cycle_num} | {t.strftime('%H:%M:%S ET')} | "
              f"elapsed={elapsed/60:.1f}m | remaining={remaining/60:.1f}m | "
              f"notional=${session_notional:.2f} ---")

        try:
            results = scan_and_execute(
                client, cycle_num, min_frac_in,
                passive_offset_cents, aggressive_threshold, phase_name,
            )
            if results:
                log_event(f"{phase_name}_trade", {"cycle": cycle_num, "results": results})
            else:
                logger.info("  No new signals this cycle")
        except Exception as e:
            logger.error("Cycle %d crashed: %s", cycle_num, e)
            traceback.print_exc()

        # Interruptible wait
        wait_end = time.time() + interval_s
        while time.time() < wait_end and not shutdown and time.time() < end_time:
            time.sleep(0.5)

    logger.info("[%s] Scan loop ended after %d cycles", phase_name, cycle_num)


def main():
    global filled_tickers

    t = now_et()
    print("=" * 80)
    print("  UWAM DAEMON OVERNIGHT RUN — Mar 22 Contracts")
    print(f"  Started:        {t.strftime('%I:%M:%S %p ET')}")
    print(f"  Target:         {TARGET}")
    print(f"  Excluded:       {CITY_EXCLUDE_WF}")
    print(f"  Sizing:         ${FIXED_NOTIONAL}/trade, B-only, YES<{MAX_YES_PRICE*100:.0f}c")
    print(f"  Phase 1:        Now → 4:00 AM ET | 5m interval | frac_in>=0.60 | passive 2c | agg>=0.80")
    print(f"  Phase 2:        4:00 AM ET | Position health check | exit if frac_in<0.55")
    print(f"  Phase 3:        After P2 → 90 min | 15s interval | frac_in>=0.55 | passive 1-2c | agg>=0.70")
    print("=" * 80)
    print()

    # ── Connect ──
    client = connect_trading()
    balance = get_balance_dollars(client)
    print(f"  Connected (TRADE mode) — balance: ${balance:.2f}")

    if balance < MIN_BALANCE_DOLLARS:
        print(f"  ERROR: Balance ${balance:.2f} < ${MIN_BALANCE_DOLLARS}. Aborting.")
        return

    # ── Verify API is working ──
    print("\n  Verifying API connectivity...")
    if not verify_api_working(client):
        print("  FATAL: API verification failed. Cannot proceed safely.")
        return
    print("  API verified ✓")

    # ── Load existing positions for dedup ──
    existing = get_existing_positions(client)
    filled_tickers.update(existing.keys())
    print(f"\n  Existing Mar 22 positions ({len(existing)}):")
    for t_ticker, info in existing.items():
        print(f"    {t_ticker}: {info['abs_qty']}x {info['side']}")
    print()

    # ── Initial ensemble fetch ──
    fetch_ensembles(force=True)
    print()

    # ══════════════════════════════════════════════════════════════
    #  PHASE 1: Now → 4:00 AM ET
    # ══════════════════════════════════════════════════════════════
    phase1_end = datetime(2026, 3, 22, 4, 0, 0, tzinfo=ET)
    seconds_to_4am = max(0, (phase1_end - now_et()).total_seconds())

    if seconds_to_4am > 0:
        print(f"\n{'='*80}")
        print(f"  PHASE 1: Scanning until 4:00 AM ET ({seconds_to_4am/60:.0f} min)")
        print(f"  Interval: 5 min | frac_in >= 0.60 | passive 2c below | aggressive >= 0.80")
        print(f"{'='*80}")

        run_scan_loop(
            client=client,
            duration_s=seconds_to_4am,
            interval_s=300,           # 5 minutes
            min_frac_in=0.60,
            passive_offset_cents=2,
            aggressive_threshold=0.80,
            phase_name="P1",
            ensemble_refresh_s=300,   # refresh ensemble every 5 min
        )
    else:
        print("  Already past 4:00 AM — skipping Phase 1")

    if shutdown:
        print("\n  Shutdown requested — skipping remaining phases")
        _print_final_summary(client, existing)
        return

    # ══════════════════════════════════════════════════════════════
    #  PHASE 2: Position Health Check at 4:00 AM
    # ══════════════════════════════════════════════════════════════
    print(f"\n{'='*80}")
    print(f"  PHASE 2: POSITION HEALTH CHECK")
    print(f"  Waiting for fresh 00z ECMWF data, then checking all positions")
    print(f"{'='*80}")

    # Save old ensemble for comparison
    old_cache = dict(ensemble_cache)

    # Wait for fresh 00z data (or proceed after timeout)
    fresh_ensembles = wait_for_fresh_ensemble(old_cache, max_wait_min=60)

    if shutdown:
        _print_final_summary(client, existing)
        return

    # Re-verify API before exiting positions
    if not verify_api_working(client):
        print("  FATAL: API broken before position check. Halting.")
        return

    # Check all positions and exit deteriorated ones
    exit_results = check_and_exit_deteriorated(client, fresh_ensembles, exit_threshold=0.55)
    log_event("position_health_check", {"results": exit_results})

    # Brief pause after exits
    time.sleep(2)

    # Refresh position list (some may have been exited)
    existing_after = get_existing_positions(client)
    filled_tickers.clear()
    filled_tickers.update(existing_after.keys())
    balance = get_balance_dollars(client)
    print(f"\n  Post-check balance: ${balance:.2f}")
    print(f"  Active positions: {len(existing_after)}")

    if shutdown:
        _print_final_summary(client, existing)
        return

    # ══════════════════════════════════════════════════════════════
    #  PHASE 3: Live Signal Scan — 90 minutes, 15-second intervals
    # ══════════════════════════════════════════════════════════════
    print(f"\n{'='*80}")
    print(f"  PHASE 3: LIVE SIGNAL SCAN — 90 minutes")
    print(f"  Interval: 15 sec | frac_in >= 0.55 | passive 1-2c below | aggressive >= 0.70")
    print(f"{'='*80}")

    run_scan_loop(
        client=client,
        duration_s=5400,          # 90 minutes
        interval_s=15,            # 15 seconds
        min_frac_in=0.55,         # production threshold
        passive_offset_cents=2,   # 1-2c below (using 2c for safety)
        aggressive_threshold=0.70,
        phase_name="P3",
        ensemble_refresh_s=120,   # refresh ensemble every 2 min during active phase
    )

    _print_final_summary(client, existing)


def _print_final_summary(client: KalshiClient, original_positions: dict):
    print()
    print("=" * 80)
    print("  SESSION COMPLETE")
    print("=" * 80)
    print(f"  Session notional: ${session_notional:.2f}")
    print(f"  New tickers:      {len(filled_tickers - set(original_positions.keys()))}")
    for t in sorted(filled_tickers - set(original_positions.keys())):
        print(f"    {t}")
    if city_session_notional:
        print(f"  City breakdown:")
        for city, n in sorted(city_session_notional.items(), key=lambda x: -x[1]):
            print(f"    {city:<20s} ${n:.2f}")
    try:
        final = get_balance_dollars(client)
        print(f"  Final balance:    ${final:.2f}")
    except Exception:
        pass
    print("=" * 80)


if __name__ == "__main__":
    main()
