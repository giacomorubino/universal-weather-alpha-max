#!/usr/bin/env python3
"""Temporary active manager for Denver B86.5 position.

Monitors NO bid price and exits on stop-loss or take-profit.
DELETE THIS SCRIPT after March 21 2026 — it is single-use.

Usage (WSL):
    # Dry run (monitors and logs, no orders):
    python scripts/_denver_active_manager.py

    # Live (will actually sell to exit):
    python scripts/_denver_active_manager.py --live
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, time as dt_time
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient

# ── Config ──
TICKER = "KXHIGHDEN-26MAR21-B86.5"
STOP_LOSS_NO_BID = 75    # cents — sell if NO bid <= this
TAKE_PROFIT_NO_BID = 86  # cents — sell if NO bid >= this
POLL_INTERVAL_S = 30
SHUTDOWN_TIME_ET = dt_time(21, 0)  # 9 PM ET
FILL_WAIT_S = 10          # wait for resting order to fill before re-pricing
MAX_REPRICE_ATTEMPTS = 3  # max aggressive re-prices

ET = ZoneInfo("America/New_York")


def log(msg: str) -> None:
    ts = datetime.now(ET).strftime("%H:%M:%S ET")
    print(f"[{ts}] {msg}", flush=True)


def get_live_position(client: KalshiClient) -> int:
    """Return current NO position qty (negative = short NO, positive = long NO held).

    Returns the raw position_fp value. For NO positions this is negative.
    We return abs(qty) if position is NO (negative), 0 if no position.
    """
    resp = client.get_positions(ticker=TICKER)
    for p in resp.get("market_positions", []):
        if p.get("ticker") == TICKER:
            pos_fp = float(p.get("position_fp", "0"))
            if pos_fp < 0:
                # Negative = we hold NO contracts
                return abs(int(pos_fp))
            elif pos_fp > 0:
                # Positive = we hold YES contracts (shouldn't happen)
                log(f"WARNING: holding YES position ({pos_fp}), not NO")
                return 0
            else:
                return 0
    return 0


def get_no_bid_cents(client: KalshiClient) -> int | None:
    """Get current NO bid in cents (= what we'd receive selling NO).

    NO bid = 100 - YES ask.
    """
    mkt = client.get_market(TICKER)
    yes_ask = mkt.get("yes_ask_dollars")
    if yes_ask is not None:
        return 100 - int(round(float(yes_ask) * 100))

    # Fallback: check orderbook directly
    ob = client.get_orderbook(TICKER, depth=1)
    # NO bid = best bid on NO side
    no_bids = ob.get("no", {}).get("bids", []) if "no" in ob else []
    if no_bids:
        return int(round(float(no_bids[0].get("price", 0)) * 100))

    # Last fallback: derive from yes_bid
    yes_bid = mkt.get("yes_bid_dollars")
    if yes_bid is not None:
        # NO ask = 100 - yes_bid, NO bid would be lower; not reliable
        log("WARNING: only YES bid available, NO bid unknown")
        return None

    return None


def sell_no_position(client: KalshiClient, qty: int, price_cents: int,
                     dry_run: bool) -> bool:
    """Sell NO to exit. Returns True if fully filled."""
    if dry_run:
        log(f"[DRY RUN] Would SELL {qty}x NO @{price_cents}c "
            f"(proceeds=${qty * price_cents / 100:.2f})")
        return True

    log(f"SELLING {qty}x NO @{price_cents}c ...")
    try:
        resp = client.place_order(
            ticker=TICKER,
            side="no",
            action="sell",
            count=qty,
            price=price_cents,
            type="limit",
        )
        order = resp.get("order", {})
        oid = order.get("order_id", "???")
        status = order.get("status", "unknown")
        filled = int(float(order.get("fill_count_fp", "0")))
        remaining = int(float(order.get("remaining_count_fp", str(qty))))

        log(f"  order_id={oid} status={status} filled={filled} remaining={remaining}")

        if status == "executed" or remaining == 0:
            log(f"  FULLY FILLED — position closed")
            return True

        if status == "resting":
            # Wait for fill, then re-price if needed
            for attempt in range(MAX_REPRICE_ATTEMPTS):
                log(f"  Resting — waiting {FILL_WAIT_S}s for fill (attempt {attempt+1})...")
                time.sleep(FILL_WAIT_S)

                # Check order status
                try:
                    orders_resp = client.get_orders(ticker=TICKER, status="resting")
                    resting = [o for o in orders_resp.get("orders", [])
                               if o.get("order_id") == oid]
                    if not resting:
                        log(f"  Order no longer resting — checking position...")
                        remaining_pos = get_live_position(client)
                        if remaining_pos == 0:
                            log(f"  FULLY FILLED — position closed")
                            return True
                        else:
                            log(f"  Partial fill, {remaining_pos} remaining")
                            qty = remaining_pos
                            # Cancel and re-price more aggressively
                            break
                    else:
                        rem_now = int(float(resting[0].get("remaining_count_fp", "0")))
                        if rem_now == 0:
                            log(f"  FULLY FILLED — position closed")
                            return True
                        log(f"  Still resting, {rem_now} remaining")
                except Exception as e:
                    log(f"  Error checking order: {e}")

                # Cancel and re-price
                try:
                    client.cancel_order(oid)
                    log(f"  Cancelled order {oid}")
                except Exception as e:
                    log(f"  Cancel failed: {e}")
                    # Might have filled between check and cancel
                    remaining_pos = get_live_position(client)
                    if remaining_pos == 0:
                        log(f"  Position is 0 — must have filled")
                        return True

                # Re-read position and re-price more aggressively
                remaining_pos = get_live_position(client)
                if remaining_pos == 0:
                    log(f"  FULLY FILLED after cancel — position closed")
                    return True

                # Drop price by 1c each attempt for faster fill
                price_cents = max(1, price_cents - 1)
                qty = remaining_pos
                log(f"  Re-pricing: SELL {qty}x NO @{price_cents}c (more aggressive)")
                resp = client.place_order(
                    ticker=TICKER, side="no", action="sell",
                    count=qty, price=price_cents, type="limit",
                )
                order = resp.get("order", {})
                oid = order.get("order_id", "???")
                status = order.get("status", "unknown")
                filled = int(float(order.get("fill_count_fp", "0")))
                log(f"  order_id={oid} status={status} filled={filled}")
                if status == "executed":
                    log(f"  FULLY FILLED — position closed")
                    return True

            # After all attempts, check final state
            remaining_pos = get_live_position(client)
            if remaining_pos == 0:
                return True
            log(f"  WARNING: {remaining_pos} contracts still held after {MAX_REPRICE_ATTEMPTS} re-prices")
            return False

        return False

    except Exception as e:
        log(f"  SELL FAILED: {e}")
        return False


def run_test(client: KalshiClient) -> bool:
    """Pre-flight checks. Returns True if everything looks good."""
    log("=" * 60)
    log("PRE-FLIGHT TEST")
    log("=" * 60)

    # 1. Can we read the market?
    try:
        mkt = client.get_market(TICKER)
        status = mkt.get("status", "?")
        log(f"  Market status: {status}")
        if status != "active":
            log(f"  FAIL: market is not active ({status})")
            return False
    except Exception as e:
        log(f"  FAIL: cannot read market: {e}")
        return False

    # 2. Can we get NO bid?
    no_bid = get_no_bid_cents(client)
    if no_bid is None:
        log(f"  FAIL: cannot determine NO bid price")
        return False
    log(f"  NO bid: {no_bid}c")

    # 3. Is NO bid between our thresholds? (sanity check)
    if no_bid <= STOP_LOSS_NO_BID:
        log(f"  WARNING: NO bid ({no_bid}c) is ALREADY at/below stop loss ({STOP_LOSS_NO_BID}c)")
        log(f"  Manager would trigger immediate exit!")
    elif no_bid >= TAKE_PROFIT_NO_BID:
        log(f"  WARNING: NO bid ({no_bid}c) is ALREADY at/above take profit ({TAKE_PROFIT_NO_BID}c)")
        log(f"  Manager would trigger immediate exit!")
    else:
        log(f"  NO bid ({no_bid}c) is between thresholds [{STOP_LOSS_NO_BID}c, {TAKE_PROFIT_NO_BID}c] — OK")

    # 4. Can we read position?
    qty = get_live_position(client)
    log(f"  Position: {qty}x NO")
    if qty == 0:
        log(f"  FAIL: no position found for {TICKER}")
        return False

    # 5. Time check
    now_et = datetime.now(ET)
    log(f"  Time: {now_et.strftime('%H:%M:%S ET')}")
    if now_et.time() >= SHUTDOWN_TIME_ET:
        log(f"  FAIL: past shutdown time ({SHUTDOWN_TIME_ET})")
        return False

    # 6. Balance check
    bal = client.get_balance()
    balance = bal.get("balance", 0) / 100.0
    log(f"  Balance: ${balance:.2f}")

    log(f"  ALL CHECKS PASSED")
    log("=" * 60)
    return True


def main():
    parser = argparse.ArgumentParser(description="Denver B86.5 active manager")
    parser.add_argument("--live", action="store_true",
                        help="Actually place sell orders (default: dry run)")
    parser.add_argument("--test-only", action="store_true",
                        help="Run pre-flight tests only, then exit")
    args = parser.parse_args()

    dry_run = not args.live
    mode_str = "DRY RUN" if dry_run else "*** LIVE ***"

    log(f"Denver Active Manager — {mode_str}")
    log(f"Ticker: {TICKER}")
    log(f"Stop loss:   NO bid <= {STOP_LOSS_NO_BID}c")
    log(f"Take profit: NO bid >= {TAKE_PROFIT_NO_BID}c")
    log(f"Poll: every {POLL_INTERVAL_S}s | Shutdown: {SHUTDOWN_TIME_ET.strftime('%I:%M %p')} ET")
    log("")

    # Connect
    ROOT = Path(__file__).resolve().parents[1]
    env = load_env(ROOT / ".env")
    pred_env = Path("/mnt/c/Users/giaco/projects/predmarket/.env")
    if pred_env.exists():
        env.update({k: v for k, v in load_env(pred_env).items() if k not in env})

    client_mode = "trade" if not dry_run else "read"
    client = KalshiClient.from_env(env, mode=client_mode)
    log(f"Connected ({client_mode} mode)")

    # Pre-flight
    if not run_test(client):
        log("PRE-FLIGHT FAILED — aborting")
        return 1

    if args.test_only:
        log("Test-only mode — exiting")
        return 0

    # Main loop
    log("")
    log(f"Starting monitor loop ({mode_str})...")
    log("")

    tick = 0
    while True:
        try:
            now_et = datetime.now(ET)

            # Shutdown check
            if now_et.time() >= SHUTDOWN_TIME_ET:
                log(f"Past {SHUTDOWN_TIME_ET.strftime('%I:%M %p')} ET — shutting down")
                break

            # Read position
            qty = get_live_position(client)
            if qty == 0:
                log("Position is 0 — nothing to manage. Exiting.")
                break

            # Read price
            no_bid = get_no_bid_cents(client)
            if no_bid is None:
                log(f"  Cannot read NO bid — skipping tick")
                time.sleep(POLL_INTERVAL_S)
                continue

            tick += 1

            # Check thresholds
            if no_bid <= STOP_LOSS_NO_BID:
                log(f"*** STOP LOSS *** NO bid={no_bid}c <= {STOP_LOSS_NO_BID}c | qty={qty}")
                closed = sell_no_position(client, qty, no_bid, dry_run)
                if closed or dry_run:
                    log("Position closed. Exiting.")
                    break
                else:
                    log("WARNING: sell did not fully fill — will retry next tick")

            elif no_bid >= TAKE_PROFIT_NO_BID:
                log(f"*** TAKE PROFIT *** NO bid={no_bid}c >= {TAKE_PROFIT_NO_BID}c | qty={qty}")
                closed = sell_no_position(client, qty, no_bid, dry_run)
                if closed or dry_run:
                    log("Position closed. Exiting.")
                    break
                else:
                    log("WARNING: sell did not fully fill — will retry next tick")

            else:
                # Normal tick — log every 5th tick (2.5 min) to reduce noise
                if tick % 5 == 1:
                    log(f"  tick#{tick} NO_bid={no_bid}c qty={qty} "
                        f"[SL<={STOP_LOSS_NO_BID}c | TP>={TAKE_PROFIT_NO_BID}c] — holding")

            time.sleep(POLL_INTERVAL_S)

        except KeyboardInterrupt:
            log("Interrupted — exiting (position NOT closed)")
            break
        except Exception as e:
            log(f"ERROR: {e}")
            time.sleep(POLL_INTERVAL_S)

    # Final state
    log("")
    try:
        qty = get_live_position(client)
        log(f"Final position: {qty}x NO")
        bal = client.get_balance()
        log(f"Final balance: ${bal.get('balance', 0) / 100:.2f}")
    except Exception:
        pass

    return 0


if __name__ == "__main__":
    sys.exit(main())
