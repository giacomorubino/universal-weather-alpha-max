#!/usr/bin/env python3
"""Execute Austin B90.5 signal — passive bid 1c below ask."""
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

ticker = "KXHIGHAUS-26MAR22-B90.5"

# Get live market
mkt = client.get_market(ticker)
yb = mkt.get("yes_bid_dollars", "?")
ya = mkt.get("yes_ask_dollars", "?")
print("Market:", ticker)
print("  YES bid={} YES ask={}".format(yb, ya))

yb_f = float(yb) if yb != "?" else None
ya_f = float(ya) if ya != "?" else None

no_ask = int(round((1.0 - yb_f) * 100)) if yb_f is not None else None
no_bid = int(round((1.0 - ya_f) * 100)) if ya_f is not None else None
print("  NO bid={}c  NO ask={}c".format(no_bid, no_ask))

# Our bid = NO ask - 1c (passive, 1c cheaper than crossing)
bid_price = no_ask - 1
print("  Our bid: {}c NO (1c below ask)".format(bid_price))

# Size: $50 fixed notional
n_contracts = int(50.0 / (bid_price / 100.0))
cost = n_contracts * bid_price / 100.0
print("  Size: {}x NO @{}c = ${:.2f}".format(n_contracts, bid_price, cost))

# Place order
print()
print("PLACING ORDER...")
oid = str(uuid.uuid4())
result = client.place_order(
    ticker=ticker,
    side="no",
    action="buy",
    count=n_contracts,
    price=bid_price,
    type="limit",
    client_order_id=oid,
)

order = result.get("order", {})
print("  Order ID:", order.get("order_id", "?"))
print("  Status:", order.get("status", "?"))
print("  Fill:", order.get("fill_count_fp", "0"))
print("  Remaining:", order.get("remaining_count_fp", "?"))
print("  NO price:", order.get("no_price_dollars", "?"))

bal = client.get_balance()
print("  Balance: ${:.2f}".format(bal.get("balance", 0) / 100))
