#!/usr/bin/env python3
"""Sweep remaining Philly — cancel and sell very aggressively."""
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

# Cancel all resting sell orders
orders = client.get_orders(ticker=ticker)
for o in orders.get("orders", []):
    if o.get("status") == "resting" and o.get("action") == "sell":
        oid = o.get("order_id")
        print("Cancelling {}".format(oid))
        client.cancel_order(oid)

# Check remaining position
pos = client.get_positions(ticker=ticker)
qty = 0
for p in pos.get("market_positions", []):
    if p.get("ticker") == ticker:
        qty = abs(int(float(str(p.get("position_fp", "0")))))

if qty == 0:
    print("Fully closed!")
else:
    mkt = client.get_market(ticker)
    yb = float(mkt.get("yes_bid_dollars", "0"))
    ya = float(mkt.get("yes_ask_dollars", "0"))
    no_bid = int(round((1.0 - ya) * 100))

    # Sell at 5c below bid — just get out
    sell_price = max(1, no_bid - 5)
    print("Remaining: {}x NO | NO bid={}c | selling @{}c".format(qty, no_bid, sell_price))

    result = client.place_order(
        ticker=ticker, side="no", action="sell",
        count=qty, price=sell_price, type="limit",
        client_order_id=str(uuid.uuid4()),
    )
    order = result.get("order", {})
    print("Status: {} | Fill: {} | Remaining: {}".format(
        order.get("status"), order.get("fill_count_fp"), order.get("remaining_count_fp")))

bal = client.get_balance()
print("Balance: ${:.2f}".format(bal.get("balance", 0) / 100))
