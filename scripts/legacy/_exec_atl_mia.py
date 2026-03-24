#!/usr/bin/env python3
"""Execute Atlanta and Miami NO orders."""
import sys, time, json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient
from uwam.risk.sizing import kalshi_fee

ROOT = Path(__file__).resolve().parents[1]
env = load_env(ROOT / ".env")
pred_env = Path("/mnt/c/Users/giaco/projects/predmarket/.env")
if pred_env.exists():
    env.update({k: v for k, v in load_env(pred_env).items() if k not in env})
client = KalshiClient.from_env(env, mode="trade")

bal = client.get_balance()
balance = bal.get("balance", 0) / 100.0
print(f"Balance: ${balance:.2f}")
print()

TARGETS = [
    ("KXHIGHTATL-26MAR21-B80.5", "Atlanta", 0.840),
    ("KXHIGHMIA-26MAR21-B77.5", "Miami", 0.760),
]
FIXED = 50.0

results = []
for ticker, city, frac in TARGETS:
    mkt = client.get_market(ticker)
    yb = mkt.get("yes_bid_dollars")
    ya = mkt.get("yes_ask_dollars")
    if yb is None:
        print(f"{ticker}: NO QUOTE")
        continue
    no_ask_cents = 100 - int(round(float(yb) * 100))
    no_ask = no_ask_cents / 100.0
    n = int(min(FIXED, 200.0) / no_ask)
    cost = n * no_ask
    yc = int(round(float(yb) * 100))
    fee = kalshi_fee(n, yc, 0.07)
    print(f"{ticker} ({city}) frac_in={frac:.3f}")
    print(f"  YES_bid=${float(yb):.2f} YES_ask=${float(ya):.2f} NO_ask={no_ask_cents}c")
    print(f"  BUY {n}x NO @{no_ask_cents}c  cost=${cost:.2f}  fee=${fee:.2f}")

    resp = client.place_order(
        ticker=ticker, side="no", action="buy",
        count=n, price=no_ask_cents, type="limit")
    od = resp.get("order", {})
    oid = od.get("order_id", "???")
    status = od.get("status", "???")
    print(f"  -> order_id={oid} status={status}")
    results.append({"ticker": ticker, "city": city, "n": n,
                    "price": no_ask_cents, "status": status, "order_id": oid})
    time.sleep(0.2)

print()
fb = client.get_balance()
print(f"Final balance: ${fb.get('balance', 0) / 100.0:.2f}")

log = ROOT / "data" / "daemon" / "manual_orders.jsonl"
with open(log, "a") as f:
    f.write(json.dumps({
        "ts": datetime.now(ZoneInfo("UTC")).isoformat(),
        "action": "execute_atlanta_miami",
        "results": results,
    }, default=str) + "\n")
print(f"Logged to {log}")
