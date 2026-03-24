#!/usr/bin/env python3
"""Cancel remaining Philly order and re-submit lower to sweep the book."""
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

# Cancel the resting order
orders = client.get_orders(ticker=ticker)
for o in orders.get("orders", []):
    if o.get("status") == "resting" and o.get("action") == "sell":
        oid = o.get("order_id")
        remaining = o.get("remaining_count_fp", "0")
        print("Cancelling order {} (remaining={})".format(oid, remaining))
        client.cancel_order(oid)
        print("  Cancelled")

# Check current position
pos = client.get_positions(ticker=ticker)
qty = 0
for p in pos.get("market_positions", []):
    if p.get("ticker") == ticker:
        qty = abs(int(float(str(p.get("position_fp", "0")))))

if qty == 0:
    print("Position already closed!")
else:
    # Get fresh market
    mkt = client.get_market(ticker)
    yb = float(mkt.get("yes_bid_dollars", "0"))
    ya = float(mkt.get("yes_ask_dollars", "0"))
    no_bid = int(round((1.0 - ya) * 100))

    # Sell aggressively — 2c below current bid to sweep
    sell_price = max(1, no_bid - 2)
    print()
    print("Remaining: {}x NO".format(qty))
    print("Current: NO bid={}c".format(no_bid))
    print("Selling {}x NO @{}c (2c below bid to sweep)".format(qty, sell_price))

    result = client.place_order(
        ticker=ticker, side="no", action="sell",
        count=qty, price=sell_price, type="limit",
        client_order_id=str(uuid.uuid4()),
    )
    order = result.get("order", {})
    print("  Status: {}".format(order.get("status", "?")))
    print("  Fill: {}".format(order.get("fill_count_fp", "0")))
    print("  Remaining: {}".format(order.get("remaining_count_fp", "?")))

bal = client.get_balance()
print("\nBalance: ${:.2f}".format(bal.get("balance", 0) / 100))
