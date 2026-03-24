#!/usr/bin/env python3
"""Cancel Philadelphia B58.5 — wrong side analysis."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient

ROOT = Path(__file__).resolve().parents[1]
env = load_env(ROOT / ".env")
pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
env.update({k: v for k, v in pred_env.items() if k not in env})
client = KalshiClient.from_env(env, mode="trade")

ticker = "KXHIGHPHIL-26MAR23-B58.5"

orders = client.get_orders(ticker=ticker)
for o in orders.get("orders", []):
    if o.get("status") == "resting":
        oid = o.get("order_id")
        filled = o.get("fill_count_fp", "0")
        remaining = o.get("remaining_count_fp", "0")
        print("Cancelling {} (filled={}, remaining={})".format(oid, filled, remaining))
        client.cancel_order(oid)
        print("  Cancelled")

# Check position
pos = client.get_positions(ticker=ticker)
for p in pos.get("market_positions", []):
    if p.get("ticker") == ticker:
        qty = int(float(str(p.get("position_fp", "0"))))
        if qty != 0:
            print("WARNING: {} contracts already filled!".format(qty))

bal = client.get_balance()
print("Balance: ${:.2f}".format(bal.get("balance", 0) / 100))
