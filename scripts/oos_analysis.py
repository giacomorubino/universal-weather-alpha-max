#!/usr/bin/env python3
"""Proper OOS analysis — split within the ensemble data range."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from uwam.replay.engine import load_ensemble_data, load_settled_markets, run_replay
from datetime import date

ens = load_ensemble_data()
mkts = load_settled_markets()

# Ensemble data range: Apr 2024 to Mar 2026
# Filter markets to this range
ens_dates = set()
for city, df in ens.items():
    ens_dates.update(df["date"].unique())
min_date = min(ens_dates)
max_date = max(ens_dates)

mkts_in_range = mkts[(mkts["event_date"] >= min_date) & (mkts["event_date"] <= max_date)]
all_dates = sorted(mkts_in_range["event_date"].unique())
print(f"Data range: {min_date} to {max_date} ({len(all_dates)} trading days with markets)")

# Multiple split points for robustness
splits = [
    ("First half / Second half", len(all_dates) // 2),
    ("First 60% / Last 40%", int(len(all_dates) * 0.6)),
    ("First 70% / Last 30%", int(len(all_dates) * 0.7)),
]

kwargs = dict(top_k=10, bankroll=1000, sizing_mode="proportional",
              allocation_pct=2.5, contract_types=["B"])

print()
print("=" * 85)
print("  OUT-OF-SAMPLE ANALYSIS — frac_in V3 (zero-parameter score)")
print("=" * 85)
print()
print("  Note: frac_in is NOT fitted to data. It is a pure ensemble geometry")
print("  statistic. There is no in-sample optimization. These splits test")
print("  temporal stability, not overfitting.")
print()

for split_name, split_idx in splits:
    train_end = all_dates[split_idx]
    test_start = all_dates[split_idx + 1]

    train_mkts = mkts_in_range[mkts_in_range["event_date"] <= train_end]
    test_mkts = mkts_in_range[mkts_in_range["event_date"] > train_end]

    r_train = run_replay(ens, train_mkts, strategy="frac_in", **kwargs)
    r_test = run_replay(ens, test_mkts, strategy="frac_in", **kwargs)
    r_rand = run_replay(ens, test_mkts, strategy="random", **kwargs)

    print(f"  --- {split_name} (split at {train_end}) ---")
    print(f"  {'Period':<25s} {'Trades':>7s} {'Sharpe':>7s} {'Hit%':>6s} {'PnL':>12s} {'MaxDD':>6s}")
    print(f"  {'-'*65}")
    print(f"  {'TRAIN':<25s} {r_train.n_trades:>7d} {r_train.sharpe:>7.3f} {r_train.hit_rate:>5.1%} "
          f"${r_train.total_pnl:>11,.2f} {r_train.max_drawdown_pct:>5.1f}%")
    print(f"  {'TEST (OOS)':<25s} {r_test.n_trades:>7d} {r_test.sharpe:>7.3f} {r_test.hit_rate:>5.1%} "
          f"${r_test.total_pnl:>11,.2f} {r_test.max_drawdown_pct:>5.1f}%")
    print(f"  {'Random NO (OOS)':<25s} {r_rand.n_trades:>7d} {r_rand.sharpe:>7.3f} {r_rand.hit_rate:>5.1%} "
          f"${r_rand.total_pnl:>11,.2f} {r_rand.max_drawdown_pct:>5.1f}%")

    if r_train.sharpe > 0 and r_test.sharpe > 0:
        decay = (r_train.sharpe - r_test.sharpe) / r_train.sharpe * 100
        print(f"  Decay: {decay:.1f}%  |  OOS/IS ratio: {r_test.sharpe / r_train.sharpe:.2f}")
    elif r_train.sharpe > 0:
        print(f"  OOS Sharpe non-positive")
    print()

# Full sample for reference
r_full = run_replay(ens, mkts_in_range, strategy="frac_in", **kwargs)
print(f"  FULL SAMPLE: {r_full.n_trades} trades, Sharpe {r_full.sharpe:.3f}, "
      f"Hit {r_full.hit_rate:.1%}, PnL ${r_full.total_pnl:,.2f}")

# Nested walk-forward (5 folds)
print()
print("=" * 85)
print("  NESTED WALK-FORWARD (5 folds, expanding window)")
print("=" * 85)
n_folds = 5
fold_size = len(all_dates) // n_folds

print(f"  {'Fold':<8s} {'Train':<25s} {'Test':<25s} {'Sharpe':>7s} {'Hit%':>6s} {'Trades':>7s}")
print(f"  {'-'*80}")

fold_sharpes = []
for fold in range(1, n_folds):
    train_dates_end = all_dates[fold * fold_size]
    test_dates_start = all_dates[fold * fold_size + 1]
    test_dates_end = all_dates[min((fold + 1) * fold_size, len(all_dates) - 1)]

    fold_train = mkts_in_range[mkts_in_range["event_date"] <= train_dates_end]
    fold_test = mkts_in_range[(mkts_in_range["event_date"] > train_dates_end) &
                              (mkts_in_range["event_date"] <= test_dates_end)]

    r_fold = run_replay(ens, fold_test, strategy="frac_in", **kwargs)
    fold_sharpes.append(r_fold.sharpe)

    t_start = all_dates[0]
    print(f"  {fold:<8d} {str(t_start)+' to '+str(train_dates_end):<25s} "
          f"{str(test_dates_start)+' to '+str(test_dates_end):<25s} "
          f"{r_fold.sharpe:>7.3f} {r_fold.hit_rate:>5.1%} {r_fold.n_trades:>7d}")

print(f"\n  All {len(fold_sharpes)} folds positive: {all(s > 0 for s in fold_sharpes)}")
print(f"  Min fold Sharpe: {min(fold_sharpes):.3f}")
print(f"  Max fold Sharpe: {max(fold_sharpes):.3f}")
print(f"  Mean fold Sharpe: {np.mean(fold_sharpes):.3f}")
print("=" * 85)
