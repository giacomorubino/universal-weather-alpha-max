#!/usr/bin/env python3
"""Debug positions API and close weakened positions."""
import sys
import json
import time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient
from uwam.risk.sizing import kalshi_fee

ROOT = Path(__file__).resolve().parents[1]
env = load_env(ROOT / ".env")
pred_env = Path("/mnt/c/Users/giaco/projects/predmarket/.env")
if pred_env.exists():
    env.update({k: v for k, v in load_env(pred_env).items() if k not in env})
client = KalshiClient.from_env(env, mode="trade")

bal = client.get_balance()
print(f"Balance: ${bal.get('balance', 0) / 100:.2f}")
print()

# ── 1. Debug: raw positions response ──
print("=" * 80)
print("  RAW POSITIONS API RESPONSE")
print("=" * 80)
resp = client.get_positions()
print(json.dumps(resp, indent=2, default=str)[:4000])
print()

# ── 2. Check per-ticker ──
print("=" * 80)
print("  PER-TICKER POSITION CHECK")
print("=" * 80)

TICKERS = [
    "KXHIGHTOKC-26MAR21-B93.5",
    "KXHIGHTDAL-26MAR21-B90.5",
    "KXHIGHTSEA-26MAR21-B48.5",
    "KXHIGHDEN-26MAR21-B86.5",
    "KXHIGHMIA-26MAR21-B77.5",
    "KXHIGHPHIL-26MAR21-B57.5",
    "KXHIGHNY-26MAR21-B55.5",
]

held = {}
for t in TICKERS:
    try:
        r = client.get_positions(ticker=t)
        positions = r.get("market_positions", [])
        if positions:
            for p in positions:
                qty = p.get("position", 0)
                side = p.get("side", "?")
                avg = p.get("average_price_paid", "?")
                print(f"  {t}: qty={qty} side={side} avg_price={avg}")
                if qty != 0:
                    held[t] = {"qty": abs(qty), "side": side}
        else:
            print(f"  {t}: no position data")
    except Exception as e:
        print(f"  {t}: ERROR {e}")

# ── 3. Recent fills ──
print()
print("=" * 80)
print("  RECENT FILLS")
print("=" * 80)
try:
    fills = client.get_fills(limit=20)
    for f in fills.get("fills", [])[:20]:
        ticker = f.get("ticker", "?")
        side = f.get("side", "?")
        action = f.get("action", "?")
        count = f.get("count", "?")
        price = f.get("price", f.get("no_price", f.get("yes_price", "?")))
        ts = str(f.get("created_time", "?"))[:19]
        print(f"  {ticker} {action} {side} qty={count} price={price} ts={ts}")
except Exception as e:
    print(f"  Error: {e}")

# ── 4. CLOSE the 3 weakened positions ──
CLOSE_TICKERS = {
    "KXHIGHTOKC-26MAR21-B93.5": 38,   # from user's portfolio
    "KXHIGHTDAL-26MAR21-B90.5": 39,
    "KXHIGHTSEA-26MAR21-B48.5": 44,
}

print()
print("=" * 80)
print("  CLOSING WEAKENED POSITIONS")
print("=" * 80)

for ticker, expected_qty in CLOSE_TICKERS.items():
    # Use held qty if available, otherwise user-reported qty
    if ticker in held:
        qty = held[ticker]["qty"]
    else:
        qty = expected_qty
        print(f"\n  WARNING: API doesn't show position for {ticker}")
        print(f"  Using user-reported qty={qty}")

    # Get current market to determine sell price
    try:
        mkt = client.get_market(ticker)
        yes_bid = mkt.get("yes_bid_dollars")
        yes_ask = mkt.get("yes_ask_dollars")
        no_bid_str = mkt.get("no_bid_dollars")
        no_ask_str = mkt.get("no_ask_dollars")

        print(f"\n  {ticker}: qty={qty}")
        print(f"    Market: yes_bid={yes_bid} yes_ask={yes_ask} "
              f"no_bid={no_bid_str} no_ask={no_ask_str}")

        # To sell NO: we need the NO bid price
        # NO bid = 100 - YES ask (in cents)
        if no_bid_str is not None:
            no_bid_cents = int(round(float(no_bid_str) * 100))
        elif yes_ask is not None:
            no_bid_cents = 100 - int(round(float(yes_ask) * 100))
        elif yes_bid is not None:
            # Worst case: use YES bid to derive
            no_bid_cents = 100 - int(round(float(yes_bid) * 100)) - 2  # 2c cushion
        else:
            print(f"    CANNOT DETERMINE PRICE — skipping")
            continue

        proceeds = qty * no_bid_cents / 100.0
        print(f"    SELL {qty}x NO @{no_bid_cents}c → ${proceeds:.2f}")

        resp = client.place_order(
            ticker=ticker,
            side="no",
            action="sell",
            count=qty,
            price=no_bid_cents,
            type="limit",
        )
        order_data = resp.get("order", {})
        oid = order_data.get("order_id", "???")
        status = order_data.get("status", "unknown")
        print(f"    -> order_id={oid} status={status}")

    except Exception as e:
        print(f"    SELL FAILED: {e}")

    time.sleep(0.2)

# ── 5. Final balance ──
print()
try:
    final_bal = client.get_balance()
    print(f"Final balance: ${final_bal.get('balance', 0) / 100:.2f}")
except Exception:
    pass
