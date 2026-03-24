#!/usr/bin/env python3
"""Check how closed positions would be doing if we kept them."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient

ROOT = Path(__file__).resolve().parents[1]
env = load_env(ROOT / ".env")
pred_env = Path("/mnt/c/Users/giaco/projects/predmarket/.env")
if pred_env.exists():
    env.update({k: v for k, v in load_env(pred_env).items() if k not in env})
client = KalshiClient.from_env(env, mode="read")

# Original primary PM window entries (Mar 20 evening, 12z ECMWF)
tickers = [
    ("KXHIGHTOKC-26MAR21-B93.5", "OKC", 38, 89),     # 38 NO @89c
    ("KXHIGHTDAL-26MAR21-B90.5", "Dallas", 39, 87),   # 39 NO @87c
    ("KXHIGHTSEA-26MAR21-B48.5", "Seattle", 44, 77),  # 44 NO @77c
]

print("IF WE KEPT THE 3 PRIMARY-WINDOW POSITIONS:")
print("=" * 95)
header = (f"  {'Ticker':<34s} {'Qty':>4s} {'Entry':>6s} "
          f"{'YES_bid':>8s} {'YES_ask':>8s} {'NO_bid':>7s} {'MTM PnL':>10s} {'Status':<12s}")
print(header)
print(f"  {'-' * 90}")

total_pnl = 0
for ticker, city, qty, entry_no_cents in tickers:
    try:
        mkt = client.get_market(ticker)
        yb = mkt.get("yes_bid_dollars", "?")
        ya = mkt.get("yes_ask_dollars", "?")
        status = mkt.get("status", "?")
        result = mkt.get("result", "")

        entry_cost = qty * entry_no_cents / 100.0

        if result == "no":
            revenue = qty * 1.0
            pnl = revenue - entry_cost
            status_str = "SETTLED NO"
        elif result == "yes":
            pnl = -entry_cost
            status_str = "SETTLED YES"
        else:
            # Mark to market using NO bid
            if ya != "?" and ya is not None:
                no_bid_now = 100 - int(round(float(ya) * 100))
            elif yb != "?" and yb is not None:
                no_bid_now = 100 - int(round(float(yb) * 100))
            else:
                no_bid_now = 0
            mtm = qty * no_bid_now / 100.0
            pnl = mtm - entry_cost
            status_str = f"ACTIVE (NO@{no_bid_now}c)"

        total_pnl += pnl
        print(f"  {ticker:<34s} {qty:>4d} {entry_no_cents:>5d}c "
              f"{str(yb):>8s} {str(ya):>8s} {'':>7s} ${pnl:>+9.2f} {status_str:<12s}")

    except Exception as e:
        print(f"  {ticker:<34s} ERROR: {e}")

print(f"  {'-' * 90}")
print(f"  {'TOTAL hypothetical PnL':>60s}: ${total_pnl:>+9.2f}")
print()

# Also show what we actually realized on these
print("WHAT WE ACTUALLY REALIZED (closed during secondary AM rebalance):")
print("=" * 95)
# OKC: sold via _debug_positions at various prices, realized -$2.38
# DAL: sold via _debug_positions, realized -$1.95
# SEA: sold via _debug_positions, realized -$0.44
# Plus the erroneous re-sell from _debug_positions today
print("  OKC: realized PnL = -$2.38 (closed during secondary rebalance)")
print("  DAL: realized PnL = -$1.95 (closed during secondary rebalance)")
print("  SEA: realized PnL = -$0.44 (closed during secondary rebalance)")
print(f"  Total realized: -$4.77")
print(f"  Plus erroneous re-sell loss: ~-$2.14")
print(f"  Net actual: ~-$6.91")
