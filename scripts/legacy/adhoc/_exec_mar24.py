#!/usr/bin/env python3
"""Execute Mar 24 signals. Strong >= 0.70 at ask, standard 0.55-0.70 at ask-1c."""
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
    ("KXHIGHNY-26MAR24-B46.5", "NYC", 0.880, "STRONG"),
    ("KXHIGHPHIL-26MAR24-B48.5", "Philadelphia", 0.860, "STRONG"),
    ("KXHIGHTSATX-26MAR24-B85.5", "San Antonio", 0.860, "STRONG"),
    ("KXHIGHTDC-26MAR24-B51.5", "Washington", 0.600, "STANDARD"),
    ("KXHIGHCHI-26MAR24-B50.5", "Chicago", 0.560, "STANDARD"),
]

for ticker, city, fi, tier in signals:
    mkt = client.get_market(ticker)
    yb = float(mkt.get("yes_bid_dollars", "0"))
    ya = float(mkt.get("yes_ask_dollars", "0"))
    no_ask = int(round((1.0 - yb) * 100))
    no_bid = int(round((1.0 - ya) * 100))

    if tier == "STRONG":
        price = no_ask  # cross spread, immediate
    else:
        price = no_ask - 1  # passive, 1c below

    n = int(50.0 / (price / 100.0))
    cost = n * price / 100.0

    print("{} ({}) fi={:.3f} {}".format(ticker, city, fi, tier))
    print("  NO bid={}c ask={}c | {} {}x @{}c = ${:.2f}".format(
        no_bid, no_ask,
        "CROSS" if tier == "STRONG" else "PASSIVE",
        n, price, cost))

    result = client.place_order(
        ticker=ticker, side="no", action="buy",
        count=n, price=price, type="limit",
        client_order_id=str(uuid.uuid4()),
    )
    order = result.get("order", {})
    print("  Status={} Fill={} Remaining={} ID={}".format(
        order.get("status"), order.get("fill_count_fp"),
        order.get("remaining_count_fp"), order.get("order_id", "?")[:12]))
    print()

bal2 = client.get_balance()
print("Balance: ${:.2f} → ${:.2f}".format(bal.get("balance", 0) / 100, bal2.get("balance", 0) / 100))
