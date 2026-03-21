#!/usr/bin/env python3
"""Raw check of Mar 16 market data — see exactly what Kalshi returns."""
import sys
import json
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient

ROOT = Path(__file__).resolve().parents[1]
env = load_env(ROOT / ".env")
pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
env.update({k: v for k, v in pred_env.items() if k not in env})
client = KalshiClient.from_env(env, mode="trade")

# Get our Mar 16 tickers
resp = client.get_orders()
orders = resp.get("orders", [])
mar16_tickers = set()
for o in orders:
    t = o.get("ticker", "")
    if "26MAR16" in t and int(float(o.get("fill_count_fp", 0))) > 0:
        mar16_tickers.add(t)

print(f"Mar 16 tickers with fills: {len(mar16_tickers)}")
print()

# Query each market directly and show RAW result
for ticker in sorted(mar16_tickers):
    try:
        market = client.get_market(ticker)
        result = market.get("result", "")
        status = market.get("status", "")
        exp_value = market.get("expiration_value", "")
        no_bid = market.get("no_bid_dollars", "")
        yes_bid = market.get("yes_bid_dollars", "")
        last = market.get("last_price_dollars", "")
        subtitle = market.get("yes_sub_title", "")

        # Parse bracket
        parts = ticker.split("-")
        bp = parts[2]
        mid = float(bp[1:])
        low = mid - 0.5
        high = mid + 0.5

        # Determine win/loss
        if result == "no":
            wl = "NO WINS (we WIN)"
        elif result == "yes":
            wl = "YES WINS (we LOSE)"
        elif result == "":
            wl = "NOT SETTLED"
        else:
            wl = f"result={result}"

        print(f"  {ticker:<34s} [{low:.0f}-{high:.0f}]  status={status:<10s} result={result or 'NONE':<5s}  "
              f"exp_val={exp_value or 'NONE':<6s}  {wl}")
        time.sleep(0.05)
    except Exception as e:
        print(f"  {ticker:<34s} ERROR: {e}")

# Also check portfolio value
print()
bal = client.get_balance()
print(f"Cash: ${bal.get('balance', 0) / 100:.2f}")
print(f"Portfolio: ${bal.get('portfolio_value', 0) / 100:.2f}")

# Check positions for settlement info
print()
print("Positions with realized PnL:")
pos_resp = client.get_positions()
for p in pos_resp.get("market_positions", []):
    ticker = p.get("ticker", "")
    if "26MAR16" not in ticker:
        continue
    realized = p.get("realized_pnl_dollars", "0")
    exposure = p.get("market_exposure_dollars", "0")
    position = p.get("position_fp", "0")
    print(f"  {ticker:<34s} pos={position:>6s} exposure=${exposure:>8s} realized_pnl=${realized:>8s}")
