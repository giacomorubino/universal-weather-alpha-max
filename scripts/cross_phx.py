#!/usr/bin/env python3
"""Cancel Phoenix resting order and resubmit at ask to cross."""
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

# Find the resting Phoenix order
resp = client.get_orders(status="resting")
phx = None
for o in resp.get("orders", []):
    if "KXHIGHTPHX-26MAR18-B101.5" in o.get("ticker", ""):
        phx = o
        break

if not phx:
    print("No resting Phoenix order found")
    sys.exit()

oid = phx["order_id"]
remaining = int(float(phx.get("remaining_count_fp", 0)))
print(f"Found: {phx['ticker']} — {remaining} remaining, id={oid[:16]}...")

# Step 1: Cancel
print("\nCancelling...")
client.cancel_order(oid)
print(f"  Cancelled")
time.sleep(0.5)

# Step 2: Resubmit at 42c NO (crossing the spread)
print(f"\nResubmitting {remaining}x @ 42c NO (crossing)...")
result = client.place_order(
    ticker="KXHIGHTPHX-26MAR18-B101.5",
    side="no", action="buy",
    count=remaining, price=42, type="limit",
)
order_data = result.get("order", {})
new_oid = order_data.get("order_id", "???")
new_status = order_data.get("status", "???")
new_filled = int(float(order_data.get("fill_count_fp", 0)))
new_rest = int(float(order_data.get("remaining_count_fp", 0)))
print(f"  {new_status}: filled={new_filled} remaining={new_rest} id={new_oid[:16]}...")

time.sleep(0.5)
bal = client.get_balance()
print(f"\nBalance: ${bal.get('balance', 0) / 100:.2f}")
