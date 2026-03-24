#!/usr/bin/env python3
"""EMERGENCY: Cancel erroneous sell orders and close any resulting positions."""
import sys
import time
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient

ROOT = Path(__file__).resolve().parents[1]
env = load_env(ROOT / ".env")
pred_env = Path("/mnt/c/Users/giaco/projects/predmarket/.env")
if pred_env.exists():
    env.update({k: v for k, v in load_env(pred_env).items() if k not in env})
client = KalshiClient.from_env(env, mode="trade")

bal = client.get_balance()
print(f"Balance: ${bal.get('balance', 0) / 100:.2f}")
print()

# ── 1. Cancel the 3 erroneous resting sell orders ──
ORDER_IDS = [
    ("20265603-3743-47ac-a18f-f4388fa1b620", "OKC B93.5"),
    ("c8043de8-7ced-4585-9973-6fd92eb9548d", "DAL B90.5"),
    ("863ec210-06b0-46c2-afe8-05d5527c22cb", "SEA B48.5"),
]

print("=" * 80)
print("  STEP 1: CANCEL ERRONEOUS RESTING ORDERS")
print("=" * 80)

for oid, label in ORDER_IDS:
    try:
        resp = client.cancel_order(oid)
        print(f"  CANCELLED {label} ({oid}): {resp}")
    except Exception as e:
        print(f"  CANCEL FAILED {label} ({oid}): {e}")
        print(f"    (may have already filled)")
    time.sleep(0.2)

# ── 2. Check if any became positions (filled before cancel) ──
print()
print("=" * 80)
print("  STEP 2: CHECK IF ORDERS FILLED (became positions)")
print("=" * 80)

TICKERS = [
    "KXHIGHTOKC-26MAR21-B93.5",
    "KXHIGHTDAL-26MAR21-B90.5",
    "KXHIGHTSEA-26MAR21-B48.5",
]

positions_to_close = []
for t in TICKERS:
    r = client.get_positions(ticker=t)
    for p in r.get("market_positions", []):
        pos_fp = p.get("position_fp", "0")
        pos = float(pos_fp) if pos_fp else 0
        exposure = p.get("market_exposure_dollars", "0")
        realized = p.get("realized_pnl_dollars", "0")
        print(f"  {t}: position_fp={pos_fp} exposure=${exposure} realized=${realized}")
        if pos != 0:
            positions_to_close.append((t, pos))

# ── 3. Close any positions that resulted from the erroneous orders ──
if positions_to_close:
    print()
    print("=" * 80)
    print("  STEP 3: CLOSING ERRONEOUS POSITIONS")
    print("=" * 80)

    for ticker, pos in positions_to_close:
        qty = abs(int(pos))
        # We sold NO erroneously, so we have negative NO = short NO
        # To close: buy NO back
        # Or if pos is positive YES, sell YES
        try:
            mkt = client.get_market(ticker)
            yes_bid = mkt.get("yes_bid_dollars")
            yes_ask = mkt.get("yes_ask_dollars")
            no_bid = mkt.get("no_bid_dollars")
            no_ask = mkt.get("no_ask_dollars")
            print(f"\n  {ticker}: pos_fp={pos} qty={qty}")
            print(f"    Market: yes_bid={yes_bid} yes_ask={yes_ask} no_bid={no_bid} no_ask={no_ask}")

            if pos < 0:
                # We are short NO (sold NO we didn't have)
                # To close: BUY NO at the ask
                if no_ask is not None:
                    no_ask_cents = int(round(float(no_ask) * 100))
                elif yes_bid is not None:
                    no_ask_cents = 100 - int(round(float(yes_bid) * 100))
                else:
                    print(f"    CANNOT DETERMINE PRICE — skipping")
                    continue

                cost = qty * no_ask_cents / 100.0
                print(f"    BUY {qty}x NO @{no_ask_cents}c to close short (cost=${cost:.2f})")
                resp = client.place_order(
                    ticker=ticker,
                    side="no",
                    action="buy",
                    count=qty,
                    price=no_ask_cents,
                    type="limit",
                )
                order_data = resp.get("order", {})
                oid = order_data.get("order_id", "???")
                status = order_data.get("status", "unknown")
                filled = order_data.get("fill_count_fp", "0")
                print(f"    -> order_id={oid} status={status} filled={filled}")

            elif pos > 0:
                # We have long YES somehow
                # To close: SELL YES at the bid
                if yes_bid is not None:
                    yes_bid_cents = int(round(float(yes_bid) * 100))
                else:
                    print(f"    CANNOT DETERMINE PRICE — skipping")
                    continue

                proceeds = qty * yes_bid_cents / 100.0
                print(f"    SELL {qty}x YES @{yes_bid_cents}c to close (proceeds=${proceeds:.2f})")
                resp = client.place_order(
                    ticker=ticker,
                    side="yes",
                    action="sell",
                    count=qty,
                    price=yes_bid_cents,
                    type="limit",
                )
                order_data = resp.get("order", {})
                oid = order_data.get("order_id", "???")
                status = order_data.get("status", "unknown")
                filled = order_data.get("fill_count_fp", "0")
                print(f"    -> order_id={oid} status={status} filled={filled}")

        except Exception as e:
            print(f"    CLOSE FAILED: {e}")

        time.sleep(0.2)
else:
    print("\n  No erroneous positions found — orders were cancelled before filling (or API not showing)")

# ── 4. Also cancel ALL remaining resting orders to be safe ──
print()
print("=" * 80)
print("  STEP 4: CHECK ALL RESTING ORDERS")
print("=" * 80)
orders = client.get_orders(status="resting")
resting = orders.get("orders", [])
if resting:
    for o in resting:
        ticker = o.get("ticker", "?")
        side = o.get("side", "?")
        action = o.get("action", "?")
        rem = o.get("remaining_count_fp", "?")
        oid = o.get("order_id", "?")
        print(f"  RESTING: {ticker} {action} {side} remaining={rem} id={oid}")
        # Cancel it
        try:
            client.cancel_order(oid)
            print(f"    -> CANCELLED")
        except Exception as e:
            print(f"    -> CANCEL FAILED: {e}")
else:
    print("  No resting orders — all clear")

# ── 5. Final state ──
print()
print("=" * 80)
print("  FINAL STATE")
print("=" * 80)
try:
    final_bal = client.get_balance()
    print(f"  Balance: ${final_bal.get('balance', 0) / 100:.2f}")
except Exception:
    pass

# Show all non-zero positions
positions = client.get_positions()
print(f"\n  Active positions:")
for p in positions.get("market_positions", []):
    pos_fp = p.get("position_fp", "0")
    pos = float(pos_fp) if pos_fp else 0
    if pos != 0:
        ticker = p.get("ticker", "?")
        exposure = p.get("market_exposure_dollars", "0")
        print(f"    {ticker}: pos_fp={pos_fp} exposure=${exposure}")
