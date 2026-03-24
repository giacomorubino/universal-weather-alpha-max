#!/usr/bin/env python3
"""Final Mar 16 P&L with actual settlement."""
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

# Aggregate fills by ticker
tickers = {}
for o in orders:
    t = o.get("ticker", "")
    if "26MAR16" not in t:
        continue
    filled = int(float(o.get("fill_count_fp", 0)))
    if filled == 0:
        continue
    if t not in tickers:
        tickers[t] = {"filled": 0, "cost": 0, "fees": 0}
    tickers[t]["filled"] += filled
    tickers[t]["cost"] += float(o.get("taker_fill_cost_dollars", 0))
    tickers[t]["fees"] += float(o.get("taker_fees_dollars", 0))

wins = []
losses = []
total_pnl = 0

print("=" * 105)
print("  MARCH 16 — FINAL SETTLEMENT RESULTS")
print("=" * 105)
print(f"  {'Ticker':<34s} {'Bracket':>8s} {'Actual':>6s} {'Fill':>5s} {'Cost':>8s} {'Rev':>8s} {'PnL':>8s} {'Result'}")
print(f"  {'-'*95}")

for ticker in sorted(tickers):
    d = tickers[ticker]
    market = client.get_market(ticker)
    result = market.get("result", "")
    exp_val = market.get("expiration_value", "")

    parts = ticker.split("-")
    mid = float(parts[2][1:])
    low = mid - 0.5
    high = mid + 0.5
    bracket = f"[{low:.0f}-{high:.0f}]"

    if result == "no":
        revenue = d["filled"] * 1.0
        pnl = revenue - d["cost"] - d["fees"]
        wl = "WIN"
        wins.append({"ticker": ticker, "pnl": pnl, "cost": d["cost"]})
    elif result == "yes":
        revenue = 0
        pnl = -d["cost"] - d["fees"]
        wl = "LOSS"
        losses.append({"ticker": ticker, "pnl": pnl, "cost": d["cost"]})
    else:
        revenue = 0
        pnl = 0
        wl = "???"

    total_pnl += pnl
    print(f"  {ticker:<34s} {bracket:>8s} {exp_val:>5s}F {d['filled']:>5d} ${d['cost']:>7.2f} "
          f"${revenue:>7.2f} ${pnl:>+7.2f} {wl}")
    time.sleep(0.03)

print(f"  {'-'*95}")

total_cost = sum(d["cost"] for d in tickers.values())
total_fees = sum(d["fees"] for d in tickers.values())
total_rev = sum(w["pnl"] + sum(d["cost"] + d["fees"] for d in [tickers[w["ticker"]]])
               for w in wins)

print(f"\n  WINS:   {len(wins)}/24 ({len(wins)/24*100:.0f}%)")
print(f"  LOSSES: {len(losses)}/24")
print(f"  Total cost:    ${total_cost:.2f}")
print(f"  Total fees:    ${total_fees:.2f}")
print(f"  NET PnL:       ${total_pnl:+.2f}")

# Breakdown
print(f"\n  Winning trades: ${sum(w['pnl'] for w in wins):+.2f}")
print(f"  Losing trades:  ${sum(l['pnl'] for l in losses):+.2f}")

# Model analysis: did frac_in ranking predict correctly?
print(f"\n{'='*105}")
print(f"  MODEL ANALYSIS — Did frac_in rank the winners higher?")
print(f"{'='*105}")

# Our top signals by frac_in score were:
# 1. MIA-B80.5 (0.460), 2. AUS-B56.5 (0.360), 3. NY-B57.5 (0.200)
# 4. AUS-B54.5 (0.120), 5. NY-B59.5 (0.100)
print(f"  Actual temperatures vs our brackets:")
for ticker in sorted(tickers):
    market = client.get_market(ticker)
    result = market.get("result", "")
    exp_val = market.get("expiration_value", "")
    parts = ticker.split("-")
    mid = float(parts[2][1:])
    series = parts[0]
    wl = "WIN" if result == "no" else "LOSS"
    print(f"    {series:<16s} actual={exp_val}F  bracket=[{mid-0.5:.0f}-{mid+0.5:.0f}]  {wl}")
    time.sleep(0.02)

# Portfolio summary
bal = client.get_balance()
cash = bal.get("balance", 0) / 100
portfolio = bal.get("portfolio_value", 0) / 100
print(f"\n  Cash: ${cash:.2f}  Portfolio: ${portfolio:.2f}")
print(f"  Starting: $969.54  Change: ${portfolio - 969.54:+.2f}")
print(f"{'='*105}")
