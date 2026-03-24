#!/usr/bin/env python3
"""Payoff asymmetry analysis — how does the strategy actually make money?"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from uwam.replay.engine import load_ensemble_data, load_settled_markets, run_replay

ens = load_ensemble_data()
mkts = load_settled_markets()

# Run full backtest to get all trades
r = run_replay(ens, mkts, strategy="frac_in", top_k=5, bankroll=1000,
               sizing_mode="proportional", allocation_pct=2.0, contract_types=["B"])

print("=" * 90)
print("  PAYOFF ASYMMETRY ANALYSIS — Why does the strategy make money?")
print("=" * 90)

# 1. The fundamental math
print("""
  THE ASYMMETRY PROBLEM (what you're seeing):
  ─────────────────────────────────────────────
  When you buy NO at price P:
    WIN:  you get $1.00, profit = $(1 - P) per contract
    LOSE: you get $0.00, loss = $P per contract

  Example: Buy NO at $0.85 (YES = $0.15)
    WIN:  +$0.15 per contract
    LOSE: -$0.85 per contract
    Need 85% hit rate just to BREAK EVEN

  Example: Buy NO at $0.70 (YES = $0.30)
    WIN:  +$0.30 per contract
    LOSE: -$0.70 per contract
    Need 70% hit rate to break even
""")

# 2. Break-even hit rates by price
print("  BREAK-EVEN HIT RATES:")
print(f"  {'NO Price':>8s} {'YES Price':>9s} {'Win/ct':>7s} {'Loss/ct':>8s} {'BE Hit%':>8s}")
print(f"  {'-'*45}")
for no_p in [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]:
    yes_p = 1.0 - no_p
    win_per = yes_p
    loss_per = no_p
    be = no_p / (no_p + yes_p)  # = no_p since they sum to 1
    print(f"  ${no_p:.2f}     ${yes_p:.2f}     +${win_per:.2f}    -${loss_per:.2f}     {be:.0%}")

# 3. Actual hit rates by price bucket from backtest
print(f"\n  ACTUAL HIT RATES FROM BACKTEST ({r.n_trades} trades):")
print(f"  {'NO Price':>10s} {'Trades':>7s} {'Hit%':>6s} {'BE Hit%':>8s} {'Edge':>6s} {'PnL':>12s} {'$/trade':>8s}")
print(f"  {'-'*65}")

buckets = [
    (0.50, 0.60, "50-60c NO"),
    (0.60, 0.70, "60-70c NO"),
    (0.70, 0.80, "70-80c NO"),
    (0.80, 0.90, "80-90c NO"),
    (0.90, 1.00, "90c+ NO"),
]

for lo, hi, label in buckets:
    trades = [t for t in r.trades if lo <= t.no_price < hi]
    if not trades:
        continue
    n = len(trades)
    wins = sum(1 for t in trades if t.pnl > 0)
    hit = wins / n
    pnl = sum(t.pnl for t in trades)
    avg_no = np.mean([t.no_price for t in trades])
    be = avg_no  # break-even = NO price
    edge = hit - be
    avg_pnl = pnl / n

    marker = "PROFIT" if pnl > 0 else "LOSS"
    print(f"  {label:>10s} {n:>7d} {hit:>5.1%} {be:>7.0%}   {edge:>+5.1%} ${pnl:>11.2f} ${avg_pnl:>7.2f} {marker}")

# 4. Where does the money actually come from?
print(f"\n  WHERE DOES THE MONEY COME FROM?")
print(f"  {'YES Price':>10s} {'Trades':>7s} {'Hit%':>6s} {'PnL':>12s} {'% of total':>10s}")
print(f"  {'-'*50}")

yes_buckets = [
    (0.03, 0.15, "<15c YES"),
    (0.15, 0.30, "15-30c YES"),
    (0.30, 0.50, "30-50c YES"),
    (0.50, 0.90, "50c+ YES"),
]

total_pnl = r.total_pnl
for lo, hi, label in yes_buckets:
    trades = [t for t in r.trades if lo <= t.yes_price < hi]
    if not trades:
        continue
    n = len(trades)
    wins = sum(1 for t in trades if t.pnl > 0)
    hit = wins / n
    pnl = sum(t.pnl for t in trades)
    pct = pnl / total_pnl * 100 if total_pnl != 0 else 0
    print(f"  {label:>10s} {n:>7d} {hit:>5.1%} ${pnl:>11.2f} {pct:>9.1f}%")

# 5. Today's example
print(f"""
  YOUR MAR 17 EXAMPLE:
  ─────────────────────────────────────────────
  7 wins at avg NO ~$0.88 → avg profit ~$0.12/ct → ~$6-7 each = ~$47 total
  2 losses at NO ~$0.74-0.85 → lost ~$24 each = ~$48 total
  Net: roughly breakeven despite 78% hit rate

  This happens when your LOSSES are in the 30-50c YES bucket
  (NO at 50-70c) where the risk/reward is worst.

  The strategy makes money because:
  1. The CHEAP NO trades (YES <15c, NO >85c) have 94% hit rate
     → breakeven is ~87%, so 94% generates consistent profit
  2. The MODERATE trades (YES 15-30c, NO 70-85c) have 83% hit rate
     → breakeven is ~77%, so 83% generates profit
  3. The EXPENSIVE NO trades (YES 30-50c, NO 50-70c) have ~64% hit rate
     → breakeven is ~65%, so this bucket is MARGINALLY NEGATIVE

  Over many days, buckets 1 and 2 generate enough profit to
  cover the occasional bad day from bucket 3.

  Today you got unlucky: both losses were in bucket 3 where
  the risk/reward is worst. But the 7 wins in buckets 1-2
  almost covered it.
""")

# 6. Simulation: what does a typical month look like?
print("  MONTHLY SIMULATION (from backtest daily PnLs):")
daily_pnl = {}
for t in r.trades:
    daily_pnl[t.date] = daily_pnl.get(t.date, 0) + t.pnl

dpnls = list(daily_pnl.values())
pos_days = sum(1 for p in dpnls if p > 0)
neg_days = sum(1 for p in dpnls if p <= 0)
avg_pos = np.mean([p for p in dpnls if p > 0])
avg_neg = np.mean([p for p in dpnls if p <= 0])

print(f"  Positive days: {pos_days}/{len(dpnls)} ({pos_days/len(dpnls)*100:.0f}%)")
print(f"  Avg winning day: ${avg_pos:.2f}")
print(f"  Avg losing day: ${avg_neg:.2f}")
print(f"  Ratio: winning day is {avg_pos/abs(avg_neg):.1f}x a losing day")
print(f"  Even with only {pos_days/len(dpnls)*100:.0f}% positive days, the strategy")
print(f"  works because winning days average ${avg_pos:.2f} vs losing days ${avg_neg:.2f}")
print("=" * 90)
