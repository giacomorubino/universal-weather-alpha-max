#!/usr/bin/env python3
"""Debug positions API — READ-ONLY, no order placement."""
import sys
import json
import time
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
print(f"Balance: ${bal.get('balance', 0) / 100:.2f}")
print()

# ── 1. Debug: raw positions response ──
print("=" * 80)
print("  RAW POSITIONS API RESPONSE")
print("=" * 80)
resp = client.get_positions()
print(json.dumps(resp, indent=2, default=str)[:4000])
print()

# ── 2. Check per-ticker ──
print("=" * 80)
print("  PER-TICKER POSITION CHECK")
print("=" * 80)

TICKERS = [
    "KXHIGHTOKC-26MAR21-B93.5",
    "KXHIGHTDAL-26MAR21-B90.5",
    "KXHIGHTSEA-26MAR21-B48.5",
    "KXHIGHDEN-26MAR21-B86.5",
    "KXHIGHMIA-26MAR21-B77.5",
    "KXHIGHPHIL-26MAR21-B57.5",
    "KXHIGHNY-26MAR21-B55.5",
]

held = {}
for t in TICKERS:
    try:
        r = client.get_positions(ticker=t)
        positions = r.get("market_positions", [])
        if positions:
            for p in positions:
                qty = p.get("position", 0)
                side = p.get("side", "?")
                avg = p.get("average_price_paid", "?")
                print(f"  {t}: qty={qty} side={side} avg_price={avg}")
                if qty != 0:
                    held[t] = {"qty": abs(qty), "side": side}
        else:
            print(f"  {t}: no position data")
    except Exception as e:
        print(f"  {t}: ERROR {e}")

# ── 3. Recent fills ──
print()
print("=" * 80)
print("  RECENT FILLS")
print("=" * 80)
try:
    fills = client.get_fills(limit=20)
    for f in fills.get("fills", [])[:20]:
        ticker = f.get("ticker", "?")
        side = f.get("side", "?")
        action = f.get("action", "?")
        count = f.get("count", "?")
        price = f.get("price", f.get("no_price", f.get("yes_price", "?")))
        ts = str(f.get("created_time", "?"))[:19]
        print(f"  {ticker} {action} {side} qty={count} price={price} ts={ts}")
except Exception as e:
    print(f"  Error: {e}")

# NOTE: Hardcoded close/sell section was removed — it blindly placed sell
# orders using stale ticker lists and fallback quantities, which caused
# erroneous positions and real money loss on 2026-03-21.
# Any closing of positions must be done through a script that reads LIVE
# position data from the API and requires explicit confirmation.
