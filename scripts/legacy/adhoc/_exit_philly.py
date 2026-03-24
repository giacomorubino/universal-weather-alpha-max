#!/usr/bin/env python3
"""Exit Philadelphia B73.5 — sell at bid (immediate)."""
import sys
import uuid
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient

ROOT = Path(__file__).resolve().parents[1]
env = load_env(ROOT / ".env")
pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
env.update({k: v for k, v in pred_env.items() if k not in env})
client = KalshiClient.from_env(env, mode="trade")

ticker = "KXHIGHPHIL-26MAR22-B73.5"

mkt = client.get_market(ticker)
yb = float(mkt.get("yes_bid_dollars", "0"))
ya = float(mkt.get("yes_ask_dollars", "0"))
no_bid = int(round((1.0 - ya) * 100))
no_ask = int(round((1.0 - yb) * 100))

print("EXITING {} — SELL AT BID".format(ticker))
print("  YES bid={:.2f} ask={:.2f}".format(yb, ya))
print("  NO bid={}c ask={}c".format(no_bid, no_ask))
print("  Selling 69x NO @{}c (crossing to bid for immediate fill)".format(no_bid))
print()

result = client.place_order(
    ticker=ticker,
    side="no",
    action="sell",
    count=69,
    price=no_bid,
    type="limit",
    client_order_id=str(uuid.uuid4()),
)

order = result.get("order", {})
print("  Order ID: {}".format(order.get("order_id", "?")))
print("  Status: {}".format(order.get("status", "?")))
print("  Fill: {}".format(order.get("fill_count_fp", "0")))
print("  Remaining: {}".format(order.get("remaining_count_fp", "?")))

bal = client.get_balance()
print("  Balance: ${:.2f}".format(bal.get("balance", 0) / 100))
