#!/usr/bin/env python3
"""Pre-flight check: verify API, balance, and Mar 22 positions."""
import sys
from pathlib import Path
from datetime import date

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient
from uwam.data.market_discovery import parse_ticker

ROOT = Path(__file__).resolve().parents[1]
TARGET = date(2026, 3, 22)

env = load_env(ROOT / ".env")
pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
env.update({k: v for k, v in pred_env.items() if k not in env})
client = KalshiClient.from_env(env, mode="trade")

# Balance
bal = client.get_balance()
balance = bal.get("balance", 0) / 100.0
print("Balance: ${:.2f}".format(balance))

# All positions
resp = client.get_positions()
positions = resp.get("market_positions", [])
mar22 = []
for p in positions:
    ticker = p.get("ticker", "")
    qty = int(float(str(p.get("position_fp", p.get("position", "0")))))
    if qty != 0:
        parsed = parse_ticker(ticker)
        if parsed and parsed["event_date"] == TARGET:
            mar22.append((ticker, qty))
            print("  {}: qty={}".format(ticker, qty))

print("Total Mar 22 positions: {}".format(len(mar22)))
if not mar22:
    print("WARNING: No Mar 22 positions found — API may be broken!")
else:
    print("API verified OK")
