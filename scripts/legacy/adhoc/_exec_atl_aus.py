#!/usr/bin/env python3
"""Execute Atlanta B64.5 and Austin B85.5 Mar 24 — standard tier, 1c below ask."""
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

bal = client.get_balance()
print("Balance: ${:.2f}".format(bal.get("balance", 0) / 100))
print()

signals = [
    ("KXHIGHTATL-26MAR24-B64.5", "Atlanta", 0.580),
    ("KXHIGHAUS-26MAR24-B85.5", "Austin", 0.560),
]

for ticker, city, fi in signals:
    mkt = client.get_market(ticker)
    yb = float(mkt.get("yes_bid_dollars", "0"))
    ya = float(mkt.get("yes_ask_dollars", "0"))
    no_ask = int(round((1.0 - yb) * 100))
    no_bid = int(round((1.0 - ya) * 100))
    price = no_ask - 1
    n = int(50.0 / (price / 100.0))

    print("{} ({}) fi={:.3f}".format(ticker, city, fi))
    print("  NO bid={}c ask={}c | BUY {}x @{}c = ${:.2f}".format(
        no_bid, no_ask, n, price, n * price / 100))

    result = client.place_order(
        ticker=ticker, side="no", action="buy",
        count=n, price=price, type="limit",
        client_order_id=str(uuid.uuid4()),
    )
    order = result.get("order", {})
    print("  Status={} Fill={} Remaining={}".format(
        order.get("status"), order.get("fill_count_fp"),
        order.get("remaining_count_fp")))
    print()

bal2 = client.get_balance()
print("Balance: ${:.2f} -> ${:.2f}".format(bal.get("balance", 0) / 100, bal2.get("balance", 0) / 100))
