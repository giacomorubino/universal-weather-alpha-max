#!/usr/bin/env python3
"""Cancel + resubmit two Austin orders at the ask to cross the spread."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient

ROOT = Path(__file__).resolve().parents[1]
env = load_env(ROOT / ".env")
pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
env.update({k: v for k, v in pred_env.items() if k not in env})
client = KalshiClient.from_env(env, mode="trade")

# Find the two Austin resting orders
resp = client.get_orders(status="resting")
orders = resp.get("orders", [])

targets = {
    "KXHIGHAUS-26MAR16-B58.5": {"cross_price": 72, "order_id": None, "remaining": 0},
    "KXHIGHAUS-26MAR16-B56.5": {"cross_price": 71, "order_id": None, "remaining": 0},
}

for o in orders:
    ticker = o.get("ticker", "")
    if ticker in targets:
        targets[ticker]["order_id"] = o["order_id"]
        targets[ticker]["remaining"] = int(float(o.get("remaining_count_fp", 0)))

# Step 1: Cancel
print("=== STEP 1: Cancel resting orders ===")
for ticker, info in targets.items():
    oid = info["order_id"]
    if oid:
        try:
            client.cancel_order(oid)
            print(f"  CANCELLED {ticker} ({info['remaining']} remaining, id={oid[:16]}...)")
        except Exception as e:
            print(f"  ERROR cancelling {ticker}: {e}")
    else:
        print(f"  {ticker}: no resting order found")

time.sleep(0.5)

# Step 2: Resubmit at the ask
print("\n=== STEP 2: Resubmit at ask to cross ===")
for ticker, info in targets.items():
    remaining = info["remaining"]
    cross_price = info["cross_price"]
    if remaining <= 0:
        print(f"  {ticker}: nothing to resubmit")
        continue

    try:
        result = client.place_order(
            ticker=ticker,
            side="no",
            action="buy",
            count=remaining,
            price=cross_price,
            type="limit",
        )
        order_data = result.get("order", {})
        new_oid = order_data.get("order_id", "???")
        new_status = order_data.get("status", "???")
        fill_count = int(float(order_data.get("fill_count_fp", 0)))
        rem_count = int(float(order_data.get("remaining_count_fp", 0)))
        print(f"  {ticker}: {remaining}x @ {cross_price}c -> {new_status} "
              f"(filled={fill_count}, remaining={rem_count})")
    except Exception as e:
        print(f"  ERROR submitting {ticker}: {e}")

time.sleep(0.5)

# Step 3: Verify
print("\n=== STEP 3: Verify ===")
bal = client.get_balance()
balance = bal.get("balance", 0)
print(f"  Balance: ${balance / 100:.2f}")

resp2 = client.get_orders()
for o in resp2.get("orders", []):
    ticker = o.get("ticker", "")
    if ticker in targets:
        status = o.get("status", "")
        filled = int(float(o.get("fill_count_fp", 0)))
        remaining = int(float(o.get("remaining_count_fp", 0)))
        oid = o.get("order_id", "")[:16]
        print(f"  {ticker}: {status} filled={filled} remaining={remaining} ({oid}...)")

print("\n=== DONE ===")
