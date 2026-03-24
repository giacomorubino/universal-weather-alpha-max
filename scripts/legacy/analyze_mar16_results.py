#!/usr/bin/env python3
"""Analyze Mar 16 settlement results — is the $100 loss normal?"""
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

# Get all Mar 16 orders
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

# Check settlement for each
total_pnl = 0
wins = 0
losses = 0
total_revenue = 0
total_cost = 0
total_fees = 0

print("=" * 100)
print("  MARCH 16 SETTLEMENT ANALYSIS")
print("=" * 100)
print()
print(f"  {'Ticker':<34s} {'Fill':>5s} {'Cost':>8s} {'Fee':>6s} {'Result':>6s} {'Revenue':>8s} {'PnL':>8s}")
print(f"  {'-'*80}")

for ticker in sorted(tickers):
    d = tickers[ticker]
    try:
        market = client.get_market(ticker)
        result = market.get("result", "pending")

        if result == "no":
            revenue = d["filled"] * 1.0
            pnl = revenue - d["cost"] - d["fees"]
            wins += 1
        elif result == "yes":
            revenue = 0
            pnl = -d["cost"] - d["fees"]
            losses += 1
        else:
            revenue = 0
            pnl = 0
            result = "PEND"

        total_pnl += pnl
        total_revenue += revenue
        total_cost += d["cost"]
        total_fees += d["fees"]

        marker = "WIN" if pnl > 0 else "LOSS" if pnl < 0 else ""
        print(f"  {ticker:<34s} {d['filled']:>5d} ${d['cost']:>7.2f} ${d['fees']:>5.2f} "
              f"{result:>6s} ${revenue:>7.2f} ${pnl:>+7.2f} {marker}")
        time.sleep(0.05)
    except Exception as e:
        print(f"  {ticker:<34s} ERROR: {e}")

print(f"  {'-'*80}")
print(f"  Total: {wins} wins, {losses} losses, {wins+losses} total")
print(f"  Revenue: ${total_revenue:.2f}  Cost: ${total_cost:.2f}  Fees: ${total_fees:.2f}")
print(f"  NET PnL: ${total_pnl:+.2f}")
hit_rate = wins / (wins + losses) if (wins + losses) > 0 else 0
print(f"  Hit rate: {hit_rate:.1%}")

# Context: is this normal?
print(f"\n{'='*100}")
print(f"  IS THIS NORMAL?")
print(f"{'='*100}")
print(f"""
  Backtest stats (full sample, 2.5% sizing):
    Average daily PnL:  ~$32/day
    Daily PnL std dev:  ~$180/day
    Hit rate:           77.6% of TRADES win
    Positive days:      ~55% of DAYS are positive (trades can win but day still lose)
    Worst day:          -$767

  Today's result: ${total_pnl:+.2f}
    Win/loss ratio: {wins}W / {losses}L ({hit_rate:.0%})
""")

if total_pnl < 0:
    # How many std devs?
    daily_std = 180  # approximate from backtest
    z_score = total_pnl / daily_std
    print(f"  This is a {abs(z_score):.1f} std dev loss ({z_score:+.1f}σ)")
    if abs(z_score) < 1:
        print(f"  VERDICT: COMPLETELY NORMAL — within 1 standard deviation")
    elif abs(z_score) < 2:
        print(f"  VERDICT: NORMAL — within 2 standard deviations (happens ~16% of days)")
    else:
        print(f"  VERDICT: UNUSUAL — investigate further")

# Break down by city
print(f"\n  By city:")
city_pnl = {}
for ticker in sorted(tickers):
    d = tickers[ticker]
    # Extract city from ticker
    parts = ticker.split("-")
    series = parts[0]
    # Map series to city (approximate)
    city = series.replace("KXHIGH", "").replace("T", "")
    if city not in city_pnl:
        city_pnl[city] = {"pnl": 0, "wins": 0, "losses": 0}

    market = client.get_market(ticker)
    result = market.get("result", "")
    if result == "no":
        pnl = d["filled"] * 1.0 - d["cost"] - d["fees"]
        city_pnl[city]["wins"] += 1
    elif result == "yes":
        pnl = -d["cost"] - d["fees"]
        city_pnl[city]["losses"] += 1
    else:
        pnl = 0
    city_pnl[city]["pnl"] += pnl
    time.sleep(0.03)

print(f"  {'City':<12s} {'W':>3s} {'L':>3s} {'PnL':>10s}")
print(f"  {'-'*32}")
for city in sorted(city_pnl, key=lambda c: city_pnl[c]["pnl"], reverse=True):
    d = city_pnl[city]
    print(f"  {city:<12s} {d['wins']:>3d} {d['losses']:>3d} ${d['pnl']:>+9.2f}")

# Check if we traded too many contracts (oversizing issue)
print(f"\n  Sizing check:")
total_contracts = sum(d["filled"] for d in tickers.values())
print(f"  Total contracts: {total_contracts}")
print(f"  Total cost: ${total_cost:.2f}")
print(f"  We had ~24 tickers — way more than the optimal 5")
print(f"  With optimal config (5 trades, 2% sizing), we would have")
print(f"  deployed ~$97 instead of ${total_cost:.2f}")

print(f"\n{'='*100}")
