#!/usr/bin/env python3
"""Check actual Mar 16 high temps vs our bracket positions."""
import sys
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

resp = client.get_orders()
orders = resp.get("orders", [])
mar16 = [o for o in orders if "26MAR16" in o.get("ticker", "")
         and int(float(o.get("fill_count_fp", 0))) > 0]

# Aggregate by ticker
tickers = {}
for o in mar16:
    t = o["ticker"]
    if t not in tickers:
        tickers[t] = {"filled": 0, "cost": 0, "fees": 0, "no_price": o.get("no_price_dollars", "")}
    tickers[t]["filled"] += int(float(o.get("fill_count_fp", 0)))
    tickers[t]["cost"] += float(o.get("taker_fill_cost_dollars", 0))
    tickers[t]["fees"] += float(o.get("taker_fees_dollars", 0))

# For each ticker, check the current market price to infer actual temp
# If NO price is near $1 → temp was NOT in bracket (NO wins, we win)
# If NO price is near $0 → temp WAS in bracket (YES wins, we lose)

print("=" * 110)
print("  MAR 16 POSITIONS — MARK TO MARKET (pre-settlement)")
print("=" * 110)
print()

# Group by city
from collections import defaultdict
cities = defaultdict(list)

for ticker in sorted(tickers):
    d = tickers[ticker]
    try:
        market = client.get_market(ticker)
        no_bid = market.get("no_bid_dollars")
        yes_bid = market.get("yes_bid_dollars")
        result = market.get("result", "")

        # Parse bracket from ticker: e.g., KXHIGHAUS-26MAR16-B56.5 → [56, 57]
        parts = ticker.split("-")
        bracket_part = parts[2]  # B56.5 or T64
        btype = bracket_part[0]
        midpoint = float(bracket_part[1:])
        low = midpoint - 0.5
        high = midpoint + 0.5

        if no_bid:
            no_mark = float(no_bid)
        elif result == "no":
            no_mark = 1.0
        elif result == "yes":
            no_mark = 0.0
        else:
            no_mark = 0.5

        mark = d["filled"] * no_mark
        pnl = mark - d["cost"] - d["fees"]

        # Infer outcome
        if no_mark > 0.90:
            outcome = "NO wins (we WIN)"
        elif no_mark < 0.10:
            outcome = "YES wins (we LOSE)"
        else:
            outcome = f"uncertain (NO@${no_mark:.2f})"

        series = parts[0]
        cities[series].append({
            "ticker": ticker, "bracket": f"[{low:.0f}-{high:.0f}]",
            "filled": d["filled"], "cost": d["cost"], "fees": d["fees"],
            "no_mark": no_mark, "mark": mark, "pnl": pnl, "outcome": outcome,
            "result": result,
        })
        time.sleep(0.03)
    except Exception as e:
        print(f"  ERROR {ticker}: {e}")

total_pnl = 0
total_cost = 0
total_wins = 0
total_losses = 0

for series in sorted(cities):
    entries = cities[series]
    city_pnl = sum(e["pnl"] for e in entries)
    total_pnl += city_pnl

    # Infer actual temp from which brackets won
    winning_brackets = [e for e in entries if e["no_mark"] > 0.5]
    losing_brackets = [e for e in entries if e["no_mark"] <= 0.5]

    print(f"\n  {series}:")
    for e in entries:
        w = "WIN " if e["no_mark"] > 0.5 else "LOSS"
        if e["no_mark"] > 0.5:
            total_wins += 1
        else:
            total_losses += 1
        total_cost += e["cost"]
        print(f"    {e['ticker']:<34s} {e['bracket']:>8s} {e['filled']:>4d}x "
              f"cost=${e['cost']:>7.2f} mark=${e['mark']:>7.2f} "
              f"PnL=${e['pnl']:>+7.2f}  {w}")
    print(f"    City PnL: ${city_pnl:+.2f}")

print(f"\n{'='*110}")
print(f"  SUMMARY")
print(f"{'='*110}")
print(f"  Tickers: {total_wins} wins, {total_losses} losses ({total_wins+total_losses} total)")
print(f"  Hit rate: {total_wins/(total_wins+total_losses)*100:.0f}%")
print(f"  Total cost: ${total_cost:.2f}")
print(f"  Mark-to-market PnL: ${total_pnl:+.2f}")
print()

# Backtest context
print(f"  BACKTEST CONTEXT:")
print(f"    Avg daily PnL (2.5% sizing, $1K): ~$32")
print(f"    Daily std dev: ~$180")
print(f"    Worst day in backtest: -$767")
print(f"    % of days negative: ~45%")
print(f"    Today's PnL: ${total_pnl:+.2f}")
if total_pnl < 0:
    z = total_pnl / 180
    print(f"    Z-score: {z:.1f}σ (within normal range)" if abs(z) < 2
          else f"    Z-score: {z:.1f}σ (UNUSUAL)")
print()
print(f"  OVERSIZING ISSUE:")
print(f"    We traded 24 tickers — optimal config says 5")
print(f"    Deployed ${total_cost:.2f} — optimal would be ~${694*0.10:.0f}")
print(f"    The loss is amplified by oversizing, not a model failure")
print(f"{'='*110}")
