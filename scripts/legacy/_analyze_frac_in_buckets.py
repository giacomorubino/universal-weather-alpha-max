"""Analyze hit rate and returns by frac_in bucket.

Find the signal strength sweet spot: which frac_in levels have
the highest hit rate AND positive returns after fees?
"""
import sys
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from uwam.config.remediated import RemediatedConfig, ReplayAssumptions
from uwam.replay.strict_engine import (
    load_ensemble_data, load_settled_markets, run_strict_replay,
)

print("Loading data...")
ens = load_ensemble_data()
mkts = load_settled_markets()

# Run base replay with ALL contracts (top_k very high to capture everything)
config = RemediatedConfig(top_k=999)  # no limit
assumptions = ReplayAssumptions.base()

print("Running full replay (no top-k limit)...")
result = run_strict_replay(ens, mkts, config=config, assumptions=assumptions, strategy="frac_in")
trades = result.trades
print(f"Total trades: {len(trades)}")

# Analyze by frac_in bucket
buckets = [
    (0.90, 1.01, "0.90-1.00"),
    (0.80, 0.90, "0.80-0.90"),
    (0.70, 0.80, "0.70-0.80"),
    (0.60, 0.70, "0.60-0.70"),
    (0.50, 0.60, "0.50-0.60"),
    (0.40, 0.50, "0.40-0.50"),
    (0.30, 0.40, "0.30-0.40"),
    (0.20, 0.30, "0.20-0.30"),
    (0.10, 0.20, "0.10-0.20"),
    (0.00, 0.10, "0.00-0.10"),
]

print("\n" + "=" * 100)
print(f"  PERFORMANCE BY frac_in BUCKET (NWS-aligned, base assumptions)")
print("=" * 100)
print(f"  {'Bucket':<12s} {'Trades':>7s} {'Wins':>6s} {'Hit%':>7s} {'PnL':>10s} "
      f"{'EV/trade':>10s} {'Avg YES':>8s} {'Avg NO':>8s} {'PF':>6s}")
print(f"  {'-'*90}")

for lo, hi, label in buckets:
    bucket_trades = [t for t in trades if lo <= t.frac_in < hi]
    if not bucket_trades:
        continue
    n = len(bucket_trades)
    wins = sum(1 for t in bucket_trades if t.pnl > 0)
    pnl = sum(t.pnl for t in bucket_trades)
    hit = wins / n
    ev = pnl / n
    avg_yes = np.mean([t.yes_price for t in bucket_trades])
    avg_no = np.mean([t.no_price for t in bucket_trades])
    gross_win = sum(t.pnl for t in bucket_trades if t.pnl > 0)
    gross_loss = sum(abs(t.pnl) for t in bucket_trades if t.pnl < 0)
    pf = gross_win / gross_loss if gross_loss > 0 else float('inf')
    print(f"  {label:<12s} {n:>7d} {wins:>6d} {hit:>6.1%} ${pnl:>9.2f} "
          f"${ev:>9.4f} {avg_yes:>7.2f} {avg_no:>7.2f} {pf:>5.2f}")

# Cross-tab: frac_in x price bucket
print("\n\n" + "=" * 100)
print(f"  CROSS-TAB: frac_in x YES price bucket (hit rate / trades / PnL)")
print("=" * 100)

price_buckets = [
    (0.00, 0.15, "<15c"),
    (0.15, 0.30, "15-30c"),
    (0.30, 0.50, "30-50c"),
    (0.50, 1.00, "50c+"),
]

frac_buckets_coarse = [
    (0.80, 1.01, "0.80+"),
    (0.60, 0.80, "0.60-0.80"),
    (0.40, 0.60, "0.40-0.60"),
    (0.20, 0.40, "0.20-0.40"),
    (0.00, 0.20, "0.00-0.20"),
]

header = f"  {'frac_in':<12s}"
for _, _, plabel in price_buckets:
    header += f" {plabel:>20s}"
header += f" {'TOTAL':>20s}"
print(header)
print(f"  {'-'*95}")

for flo, fhi, flabel in frac_buckets_coarse:
    row = f"  {flabel:<12s}"
    row_trades = [t for t in trades if flo <= t.frac_in < fhi]
    for plo, phi, plabel in price_buckets:
        cell = [t for t in row_trades if plo <= t.yes_price < phi]
        if cell:
            n = len(cell)
            wins = sum(1 for t in cell if t.pnl > 0)
            pnl = sum(t.pnl for t in cell)
            hit = wins / n
            row += f" {hit:>5.0%} n={n:<4d} ${pnl:>7.0f}"
        else:
            row += f" {'---':>20s}"
    # Total
    if row_trades:
        n = len(row_trades)
        wins = sum(1 for t in row_trades if t.pnl > 0)
        pnl = sum(t.pnl for t in row_trades)
        hit = wins / n
        row += f" {hit:>5.0%} n={n:<4d} ${pnl:>7.0f}"
    print(row)

# Find the optimal filter
print("\n\n" + "=" * 100)
print(f"  OPTIMAL FILTER SEARCH: min frac_in threshold x max YES price")
print("=" * 100)
print(f"  {'Min frac_in':>12s} {'Max YES':>8s} {'Trades':>7s} {'Hit%':>7s} {'PnL':>10s} "
      f"{'EV/trade':>10s} {'PnL/day':>10s}")
print(f"  {'-'*70}")

n_days = result.n_dates
best_ev = -999
best_config = ""

for min_frac in [0.40, 0.50, 0.60, 0.70, 0.80, 0.90]:
    for max_yes in [0.15, 0.30, 0.50, 0.90]:
        filtered = [t for t in trades if t.frac_in >= min_frac and t.yes_price < max_yes]
        if len(filtered) < 50:
            continue
        n = len(filtered)
        wins = sum(1 for t in filtered if t.pnl > 0)
        pnl = sum(t.pnl for t in filtered)
        hit = wins / n
        ev = pnl / n
        pnl_per_day = pnl / n_days if n_days > 0 else 0
        tag = ""
        if ev > best_ev:
            best_ev = ev
            best_config = f"frac>={min_frac}, YES<{max_yes}"
            tag = " <-- BEST EV"
        print(f"  {min_frac:>12.2f} {max_yes:>7.2f} {n:>7d} {hit:>6.1%} ${pnl:>9.2f} "
              f"${ev:>9.4f} ${pnl_per_day:>9.2f}{tag}")

print(f"\n  Best config: {best_config} (EV/trade = ${best_ev:.4f})")
