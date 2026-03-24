#!/usr/bin/env python3
"""Execute Mar 23 signals — San Antonio B85.5 and Austin B86.5."""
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

signals = [
    ("KXHIGHTSATX-26MAR23-B85.5", "San Antonio"),
    ("KXHIGHAUS-26MAR23-B86.5", "Austin"),
]

bal = client.get_balance()
print("Balance: ${:.2f}".format(bal.get("balance", 0) / 100))
print()

for ticker, city in signals:
    mkt = client.get_market(ticker)
    yb = float(mkt.get("yes_bid_dollars", "0"))
    ya = float(mkt.get("yes_ask_dollars", "0"))
    no_ask = int(round((1.0 - yb) * 100))  # cross price
    no_bid = int(round((1.0 - ya) * 100))   # passive price

    # Bid 1c below the ask (passive)
    bid_price = no_ask - 1
    n = int(50.0 / (bid_price / 100.0))
    cost = n * bid_price / 100.0

    print("{} ({})".format(ticker, city))
    print("  Market: YES b={:.2f} a={:.2f} | NO bid={}c ask={}c".format(yb, ya, no_bid, no_ask))
    print("  Order: BUY {}x NO @{}c = ${:.2f}".format(n, bid_price, cost))

    oid = str(uuid.uuid4())
    result = client.place_order(
        ticker=ticker, side="no", action="buy",
        count=n, price=bid_price, type="limit",
        client_order_id=oid,
    )
    order = result.get("order", {})
    print("  Status: {} | Fill: {} | Remaining: {} | ID: {}".format(
        order.get("status", "?"),
        order.get("fill_count_fp", "0"),
        order.get("remaining_count_fp", "?"),
        order.get("order_id", "?")[:12],
    ))
    print()

bal2 = client.get_balance()
print("Balance after: ${:.2f}".format(bal2.get("balance", 0) / 100))
