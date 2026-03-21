#!/usr/bin/env python3
"""Rebalance Mar 21 positions: close 3 weakened, open new qualifying.

CLOSE (sell NO to exit):
  - KXHIGHTOKC-26MAR21-B93.5  OKC     frac_in dropped 0.640 → 0.400
  - KXHIGHTDAL-26MAR21-B90.5  Dallas  frac_in dropped 0.620 → 0.360
  - KXHIGHTSEA-26MAR21-B48.5  Seattle frac_in dropped 0.680 → 0.560

BUY (new NO positions):
  - KXHIGHDEN-26MAR21-B86.5   Denver  frac_in 0.860 (extreme, already hold — add more)
  - KXHIGHMIA-26MAR21-B77.5   Miami   frac_in 0.700 (extreme, already hold — add more)
  - KXHIGHPHIL-26MAR21-B57.5  Philly  frac_in 0.600 (NEW)
  - KXHIGHNY-26MAR21-B55.5    NYC     frac_in 0.520 (NEW)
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
KELLY_PCT = 0.04
MAX_PER_TRADE = 150.0

now_et = datetime.now(ZoneInfo("America/New_York"))
print(f"Time: {now_et.strftime('%H:%M:%S ET')}")
print()

# Connect TRADE mode
env = load_env(ROOT / ".env")
pred_env = Path("/mnt/c/Users/giaco/projects/predmarket/.env")
if pred_env.exists():
    env.update({k: v for k, v in load_env(pred_env).items() if k not in env})
client = KalshiClient.from_env(env, mode="trade")
print("Connected (TRADE mode)")

# Check balance
bal = client.get_balance()
balance = bal.get("balance", 0) / 100.0
print(f"Balance: ${balance:.2f}")
print()

# ─── 1. CHECK EXISTING POSITIONS ───
print("=" * 100)
print("  CHECKING EXISTING POSITIONS")
print("=" * 100)

positions = client.get_positions()
pos_map = {}
for p in positions.get("market_positions", []):
    ticker = p.get("ticker", "")
    qty = p.get("position", 0)
    side = p.get("side", "")
    if qty != 0:
        pos_map[ticker] = {"qty": qty, "side": side, "raw": p}

our_tickers = [
    "KXHIGHDEN-26MAR21-B86.5",
    "KXHIGHMIA-26MAR21-B77.5",
    "KXHIGHTSEA-26MAR21-B48.5",
    "KXHIGHTOKC-26MAR21-B93.5",
    "KXHIGHTDAL-26MAR21-B90.5",
]

print(f"\n  {'Ticker':<34s} {'Side':>4s} {'Qty':>4s} {'Status':<10s}")
print(f"  {'-' * 56}")
for t in our_tickers:
    if t in pos_map:
        p = pos_map[t]
        print(f"  {t:<34s} {p['side']:>4s} {p['qty']:>4d} HELD")
    else:
        print(f"  {t:<34s}    -    - NOT HELD (resting order may not have filled)")

# ─── 2. CLOSE WEAKENED POSITIONS ───
CLOSE_TICKERS = [
    "KXHIGHTOKC-26MAR21-B93.5",
    "KXHIGHTDAL-26MAR21-B90.5",
    "KXHIGHTSEA-26MAR21-B48.5",
]

print()
print("=" * 100)
print("  CLOSING WEAKENED POSITIONS (selling NO)")
print("=" * 100)

close_results = []
for ticker in CLOSE_TICKERS:
    if ticker not in pos_map:
        print(f"\n  {ticker}: NO POSITION — checking for resting orders to cancel...")
        # Check for resting orders
        try:
            orders = client.get_orders(ticker=ticker, status="resting")
            resting = orders.get("orders", [])
            for o in resting:
                oid = o.get("order_id")
                if oid:
                    print(f"    Cancelling resting order {oid}...")
                    client.cancel_order(oid)
                    print(f"    Cancelled.")
                    close_results.append({"ticker": ticker, "action": "cancelled_resting", "order_id": oid})
            if not resting:
                print(f"    No resting orders found either.")
                close_results.append({"ticker": ticker, "action": "no_position"})
        except Exception as e:
            print(f"    Error checking orders: {e}")
            close_results.append({"ticker": ticker, "action": "error", "error": str(e)})
        continue

    pos = pos_map[ticker]
    qty = abs(pos["qty"])

    # Get current orderbook to find sell price
    try:
        mkt = client.get_market(ticker)
        yes_ask = mkt.get("yes_ask_dollars")
        yes_bid = mkt.get("yes_bid_dollars")

        if yes_ask is not None:
            # To SELL our NO: we sell NO at the NO bid = 100 - yes_ask
            no_bid_cents = 100 - int(round(float(yes_ask) * 100))
        elif yes_bid is not None:
            no_bid_cents = 100 - int(round(float(yes_bid) * 100))
        else:
            print(f"\n  {ticker}: CAN'T GET PRICE — skipping")
            close_results.append({"ticker": ticker, "action": "no_price"})
            continue

        # Sell at NO bid (aggressive exit)
        sell_price = no_bid_cents
        proceeds = qty * sell_price / 100.0

        print(f"\n  {ticker}: SELL {qty}x NO @{sell_price}c (NO bid)")
        print(f"    Proceeds: ${proceeds:.2f}")

        resp = client.place_order(
            ticker=ticker,
            side="no",
            action="sell",
            count=qty,
            price=sell_price,
            type="limit",
        )
        order_data = resp.get("order", {})
        oid = order_data.get("order_id", "???")
        status = order_data.get("status", "unknown")
        print(f"    -> order_id={oid} status={status}")
        close_results.append({
            "ticker": ticker, "action": "sold", "qty": qty,
            "price_cents": sell_price, "status": status, "order_id": oid,
        })

    except Exception as e:
        print(f"\n  {ticker}: SELL FAILED — {e}")
        close_results.append({"ticker": ticker, "action": "sell_failed", "error": str(e)})

    time.sleep(0.2)

# ─── 3. BUY NEW / ADD TO POSITIONS ───
BUY_TICKERS = [
    ("KXHIGHDEN-26MAR21-B86.5", "Denver", "extreme — add to existing"),
    ("KXHIGHMIA-26MAR21-B77.5", "Miami", "extreme — add to existing"),
    ("KXHIGHPHIL-26MAR21-B57.5", "Philadelphia", "NEW qualifying"),
    ("KXHIGHNY-26MAR21-B55.5", "NYC", "NEW qualifying"),
]

print()
print("=" * 100)
print("  BUYING NEW / ADDING TO POSITIONS")
print("=" * 100)

# Refresh balance after closes
try:
    bal = client.get_balance()
    balance = bal.get("balance", 0) / 100.0
    print(f"  Updated balance: ${balance:.2f}")
except Exception:
    pass

buy_results = []
for ticker, city, note in BUY_TICKERS:
    try:
        mkt = client.get_market(ticker)
        yes_bid = mkt.get("yes_bid_dollars")
        if yes_bid is None:
            print(f"\n  {ticker} ({city}): NO QUOTE — skipping")
            buy_results.append({"ticker": ticker, "action": "no_quote"})
            continue

        no_ask_cents = 100 - int(round(float(yes_bid) * 100))
        no_ask_f = no_ask_cents / 100.0

        # Size
        alloc = min(BANKROLL * KELLY_PCT, MAX_PER_TRADE)
        n = max(0, int(alloc / no_ask_f)) if no_ask_f > 0.01 else 0
        if n <= 0:
            print(f"\n  {ticker} ({city}): SIZE=0 — skipping")
            buy_results.append({"ticker": ticker, "action": "size_zero"})
            continue

        cost = n * no_ask_f
        yes_cents = int(round(float(yes_bid) * 100))
        fee = kalshi_fee(n, yes_cents, 0.07)

        print(f"\n  {ticker} ({city}) — {note}")
        print(f"    BUY {n}x NO @{no_ask_cents}c | cost=${cost:.2f} fee=${fee:.2f}")

        resp = client.place_order(
            ticker=ticker,
            side="no",
            action="buy",
            count=n,
            price=no_ask_cents,
            type="limit",
        )
        order_data = resp.get("order", {})
        oid = order_data.get("order_id", "???")
        status = order_data.get("status", "unknown")
        print(f"    -> order_id={oid} status={status}")
        buy_results.append({
            "ticker": ticker, "city": city, "action": "bought",
            "qty": n, "price_cents": no_ask_cents,
            "cost": cost, "fee": fee, "status": status, "order_id": oid,
        })

    except Exception as e:
        print(f"\n  {ticker} ({city}): BUY FAILED — {e}")
        buy_results.append({"ticker": ticker, "action": "buy_failed", "error": str(e)})

    time.sleep(0.2)

# ─── 4. FINAL STATE ───
print()
print("=" * 100)
print("  FINAL STATE")
print("=" * 100)

try:
    final_bal = client.get_balance()
    final_dollars = final_bal.get("balance", 0) / 100.0
    print(f"  Balance: ${final_dollars:.2f}")
except Exception:
    pass

print(f"\n  CLOSES:")
for r in close_results:
    print(f"    {r['ticker']}: {r['action']} "
          + (f"({r.get('qty', '')}x @{r.get('price_cents', '')}c → {r.get('status', '')})"
             if r['action'] == 'sold' else ""))

print(f"\n  BUYS:")
for r in buy_results:
    if r['action'] == 'bought':
        print(f"    {r['ticker']} ({r['city']}): {r['qty']}x @{r['price_cents']}c "
              f"${r['cost']:.2f} → {r['status']}")
    else:
        print(f"    {r['ticker']}: {r['action']}")

print("=" * 100)

# Log
log_path = ROOT / "data" / "daemon" / "manual_orders.jsonl"
log_path.parent.mkdir(parents=True, exist_ok=True)
with open(log_path, "a") as f:
    f.write(json.dumps({
        "ts": datetime.now(ZoneInfo("UTC")).isoformat(),
        "action": "rebalance",
        "closes": close_results,
        "buys": buy_results,
    }, default=str) + "\n")
print(f"\n  Logged to {log_path}")
