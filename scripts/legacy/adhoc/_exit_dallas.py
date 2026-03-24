#!/usr/bin/env python3
"""Exit Dallas B91.5 — sell 69x NO at 72c (breakeven)."""
import sys
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient

ROOT = Path(__file__).resolve().parents[1]
env = load_env(ROOT / ".env")
pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
env.update({k: v for k, v in pred_env.items() if k not in env})
client = KalshiClient.from_env(env, mode="trade")

TICKER = "KXHIGHTDAL-26MAR22-B91.5"
QTY = 69
EXIT_PRICE_CENTS = 72  # breakeven

# Pre-flight
bal = client.get_balance()
print("Balance: ${:.2f}".format(bal.get("balance", 0) / 100.0))

mkt = client.get_market(TICKER)
yb = mkt.get("yes_bid_dollars", "?")
ya = mkt.get("yes_ask_dollars", "?")
print("Market: YES bid={} ask={}".format(yb, ya))
if ya:
    no_bid = 100 - int(round(float(ya) * 100))
    print("  NO bid = {}c (immediate exit)".format(no_bid))
if yb:
    no_ask = 100 - int(round(float(yb) * 100))
    print("  NO ask = {}c".format(no_ask))
print("  Our target: SELL {}x NO @{}c (passive, breakeven)".format(QTY, EXIT_PRICE_CENTS))
print()

# Place passive sell order
print("Placing SELL order...")
resp = client.place_order(
    ticker=TICKER,
    side="no",
    action="sell",
    count=QTY,
    price=EXIT_PRICE_CENTS,
    type="limit",
)
order_data = resp.get("order", {})
order_id = order_data.get("order_id", "???")
status = order_data.get("status", "unknown")
fill_count = int(float(order_data.get("fill_count_fp", "0")))
remaining = int(float(order_data.get("remaining_count_fp", "0")))

print("  order_id: {}".format(order_id))
print("  status:   {}".format(status))
print("  fills:    {}/{}".format(fill_count, QTY))
print("  remaining: {}".format(remaining))

if status == "resting":
    print("\n  Order RESTING — passive exit at 72c, waiting for fill")
    print("  If not filled, market will settle tonight and position closes at expiry")
elif status in ("executed", "filled"):
    print("\n  FULLY FILLED at breakeven!")
else:
    print("\n  Status: {}".format(status))

# Final balance
bal2 = client.get_balance()
print("\nBalance after: ${:.2f}".format(bal2.get("balance", 0) / 100.0))
