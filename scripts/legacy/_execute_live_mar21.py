#!/usr/bin/env python3
"""Execute live NO orders for Mar 21 signals.

Targets (from signal scan):
  1. KXHIGHDEN-26MAR21-B86.5   Denver        frac_in=0.760
  2. KXHIGHMIA-26MAR21-B77.5   Miami         frac_in=0.680
  3. KXHIGHTSEA-26MAR21-B48.5  Seattle       frac_in=0.680
  4. KXHIGHTOKC-26MAR21-B93.5  Oklahoma City frac_in=0.640
  5. KXHIGHTDAL-26MAR21-B90.5  Dallas        frac_in=0.620

Bankroll: $862
Sizing: Kelly-by-tier (std tier = 4% = $34.48 per trade, cap $150)
Execution: aggressive NO at ask (limit order, immediate fill intent)
"""
import sys
import time
import json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient
from uwam.risk.sizing import kalshi_fee

ROOT = Path(__file__).resolve().parents[1]
BANKROLL = 862.0

# Target tickers
TARGETS = [
    "KXHIGHDEN-26MAR21-B86.5",
    "KXHIGHMIA-26MAR21-B77.5",
    "KXHIGHTSEA-26MAR21-B48.5",
    "KXHIGHTOKC-26MAR21-B93.5",
    "KXHIGHTDAL-26MAR21-B90.5",
]

# Kelly tier: all are 0.50-0.80 → std tier = 4%
KELLY_PCT = 0.04
MAX_PER_TRADE = 150.0

def main():
    now_et = datetime.now(ZoneInfo("America/New_York"))
    print(f"Time: {now_et.strftime('%H:%M:%S ET')}")
    print(f"Bankroll: ${BANKROLL:.2f}")
    print(f"Sizing: std tier (4% = ${BANKROLL * KELLY_PCT:.2f} per trade, cap ${MAX_PER_TRADE:.0f})")
    print()

    # Connect with TRADING keys
    env = load_env(ROOT / ".env")
    pred_env_path = Path("/mnt/c/Users/giaco/projects/predmarket/.env")
    if pred_env_path.exists():
        env.update({k: v for k, v in load_env(pred_env_path).items() if k not in env})
    client = KalshiClient.from_env(env, mode="trade")
    print("Connected to Kalshi (TRADE mode)")

    # Check balance
    bal = client.get_balance()
    balance_cents = bal.get("balance", 0)
    balance_dollars = balance_cents / 100.0
    print(f"Account balance: ${balance_dollars:.2f}")
    if balance_dollars < 50:
        print("ERROR: Balance too low. Aborting.")
        return
    print()

    # Re-fetch current orderbooks
    print("=" * 100)
    print("  LIVE ORDERBOOK CHECK")
    print("=" * 100)
    print(f"  {'Ticker':<34s} {'YesBid':>6s} {'YesAsk':>6s} {'NoBid':>6s} {'NOask':>6s} "
          f"{'Sprd':>4s} {'Cts':>4s} {'Cost':>7s} {'Fee':>5s} {'Total':>7s}")
    print(f"  {'-' * 95}")

    orders = []
    total_cost = 0.0
    total_fee = 0.0

    for ticker in TARGETS:
        try:
            market = client.get_market(ticker)
        except Exception as e:
            print(f"  {ticker:<34s} FAILED to fetch market: {e}")
            continue

        yes_bid = market.get("yes_bid_dollars")
        yes_ask = market.get("yes_ask_dollars")

        if yes_bid is None or yes_ask is None:
            # Try orderbook
            try:
                ob = client.get_orderbook(ticker, depth=1)
                book = ob.get("orderbook", {})
                yes_levels = book.get("yes", [])
                no_levels = book.get("no", [])
                if yes_levels:
                    yes_bid = yes_levels[0][0] / 100.0 if isinstance(yes_levels[0], list) else yes_levels[0] / 100.0
                if no_levels:
                    pass  # we derive from yes
            except Exception:
                pass

        if yes_bid is None:
            print(f"  {ticker:<34s} NO QUOTE - skipping")
            continue

        yes_bid_f = float(yes_bid)
        yes_ask_f = float(yes_ask) if yes_ask else None
        no_ask_cents = 100 - int(round(yes_bid_f * 100))
        no_ask_f = no_ask_cents / 100.0
        no_bid_cents = (100 - int(round(yes_ask_f * 100))) if yes_ask_f else None
        spread = (no_ask_cents - no_bid_cents) if no_bid_cents is not None else None

        # Size at updated bankroll
        alloc = min(BANKROLL * KELLY_PCT, MAX_PER_TRADE)
        n_contracts = max(0, int(alloc / no_ask_f)) if no_ask_f > 0.01 else 0

        if n_contracts <= 0:
            print(f"  {ticker:<34s} SIZE=0 at NO_ask=${no_ask_f:.2f} - skipping")
            continue

        yes_cents = int(round(yes_bid_f * 100))
        fee = kalshi_fee(n_contracts, yes_cents, 0.07)
        cost = n_contracts * no_ask_f
        total_cost += cost
        total_fee += fee

        spread_str = f"{spread}c" if spread is not None else " -"
        print(f"  {ticker:<34s} ${yes_bid_f:.2f}  "
              f"${yes_ask_f:.2f}  "
              f"${no_ask_f - (spread/100 if spread else 0):.2f}  "
              f"${no_ask_f:.2f}  {spread_str:>4s} "
              f"{n_contracts:>4d} ${cost:>6.2f} ${fee:>4.2f} ${cost+fee:>6.2f}")

        orders.append({
            "ticker": ticker,
            "side": "no",
            "action": "buy",
            "count": n_contracts,
            "price_cents": no_ask_cents,
            "cost": cost,
            "fee": fee,
        })

    print(f"  {'-' * 95}")
    print(f"  TOTAL: {len(orders)} orders, {sum(o['count'] for o in orders)} contracts | "
          f"${total_cost:.2f} cost | ${total_fee:.2f} fees | "
          f"${total_cost + total_fee:.2f} outlay")
    print(f"  Balance after: ${balance_dollars - total_cost - total_fee:.2f}")
    print()

    if not orders:
        print("No valid orders. Aborting.")
        return

    if total_cost + total_fee > balance_dollars:
        print(f"ERROR: Insufficient balance (${balance_dollars:.2f} < ${total_cost+total_fee:.2f})")
        return

    # Execute
    print("=" * 100)
    print("  EXECUTING LIVE ORDERS")
    print("=" * 100)

    results = []
    for o in orders:
        print(f"\n  Submitting: {o['ticker']} | BUY {o['count']}x NO @{o['price_cents']}c...")
        try:
            resp = client.place_order(
                ticker=o["ticker"],
                side="no",
                action="buy",
                count=o["count"],
                price=o["price_cents"],
                type="limit",
            )
            order_data = resp.get("order", {})
            oid = order_data.get("order_id", "???")
            status = order_data.get("status", "unknown")
            fill_count = order_data.get("count", 0)
            print(f"  -> order_id={oid} status={status} fill_count={fill_count}")
            results.append({
                "ticker": o["ticker"],
                "order_id": oid,
                "status": status,
                "count": o["count"],
                "price_cents": o["price_cents"],
                "response": order_data,
            })
        except Exception as e:
            print(f"  -> FAILED: {e}")
            results.append({
                "ticker": o["ticker"],
                "error": str(e),
            })

        time.sleep(0.2)  # rate limit

    # Final balance
    print()
    try:
        final_bal = client.get_balance()
        final_dollars = final_bal.get("balance", 0) / 100.0
        print(f"  Final balance: ${final_dollars:.2f} (was ${balance_dollars:.2f})")
    except Exception:
        pass

    # Summary
    print()
    print("=" * 100)
    print("  EXECUTION SUMMARY")
    print("=" * 100)
    filled = sum(1 for r in results if r.get("status") in ("executed", "filled", "resting"))
    failed = sum(1 for r in results if "error" in r)
    print(f"  Filled/Resting: {filled}")
    print(f"  Failed: {failed}")
    for r in results:
        status = r.get("status", r.get("error", "unknown"))
        print(f"    {r['ticker']}: {status}")
    print("=" * 100)

    # Log
    log_path = ROOT / "data" / "daemon" / "manual_orders.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a") as f:
        f.write(json.dumps({
            "ts": datetime.now(ZoneInfo("UTC")).isoformat(),
            "bankroll": BANKROLL,
            "results": results,
        }, default=str) + "\n")
    print(f"\n  Logged to {log_path}")


if __name__ == "__main__":
    main()
