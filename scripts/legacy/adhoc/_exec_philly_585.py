#!/usr/bin/env python3
"""Execute Philadelphia B58.5 Mar 23 — strong multi-model agreement."""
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

ticker = "KXHIGHPHIL-26MAR23-B58.5"
mkt = client.get_market(ticker)
yb = float(mkt.get("yes_bid_dollars", "0"))
ya = float(mkt.get("yes_ask_dollars", "0"))
no_ask = int(round((1.0 - yb) * 100))
no_bid = int(round((1.0 - ya) * 100))
bid_price = no_ask - 1
n = int(50.0 / (bid_price / 100.0))

print("Philadelphia B58.5 Mar 23")
print("  Multi-model: R=0.25, spread=1.1F, fi=[0.43,0.65] — strong agreement")
print("  YES b={:.2f} a={:.2f} | NO bid={}c ask={}c".format(yb, ya, no_bid, no_ask))
print("  BUY {}x NO @{}c = ${:.2f}".format(n, bid_price, n * bid_price / 100))

result = client.place_order(
    ticker=ticker, side="no", action="buy",
    count=n, price=bid_price, type="limit",
    client_order_id=str(uuid.uuid4()),
)
order = result.get("order", {})
print("  Status: {} | Fill: {} | Remaining: {}".format(
    order.get("status"), order.get("fill_count_fp"), order.get("remaining_count_fp")))

bal = client.get_balance()
print("  Balance: ${:.2f}".format(bal.get("balance", 0) / 100))
