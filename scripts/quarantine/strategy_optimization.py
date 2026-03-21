#!/usr/bin/env python3
"""Systematic parameter sweep to find optimal strategy configuration.

Tests: top-k, allocation %, min score threshold, price filters.
Reports best config by Sharpe, and verifies OOS stability.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import json
import logging

logging.basicConfig(level=logging.WARNING)

from uwam.replay.engine import load_ensemble_data, load_settled_markets, run_replay

ROOT = Path(__file__).resolve().parents[1]

print("Loading data...")
ens = load_ensemble_data()
mkts = load_settled_markets()

# Split: first 60% train, last 40% test
from datetime import date
ens_dates = set()
for city, df in ens.items():
    ens_dates.update(df["date"].unique())
mkts_range = mkts[(mkts["event_date"] >= min(ens_dates)) & (mkts["event_date"] <= max(ens_dates))]
range_dates = sorted(mkts_range["event_date"].unique())
split_idx = int(len(range_dates) * 0.6)
split_date = range_dates[split_idx]

train_mkts = mkts_range[mkts_range["event_date"] <= split_date]
test_mkts = mkts_range[mkts_range["event_date"] > split_date]
print(f"Train: {range_dates[0]} to {split_date} ({len(train_mkts)} contracts)")
print(f"Test:  {range_dates[split_idx+1]} to {range_dates[-1]} ({len(test_mkts)} contracts)")

# ═══════════════════════════════════════
# SWEEP 1: Top-K (how many trades per day)
# ═══════════════════════════════════════
print("\n" + "=" * 90)
print("  SWEEP 1: NUMBER OF TRADES PER DAY (top-k)")
print("=" * 90)

base_kwargs = dict(strategy="frac_in", bankroll=1000, sizing_mode="proportional",
                   allocation_pct=2.5, contract_types=["B"])

print(f"\n  {'top_k':>5s} {'Trades':>7s} {'Sharpe':>7s} {'Hit%':>6s} {'PnL':>12s} {'MaxDD':>6s} "
      f"{'AvgPnL':>8s} {'PF':>5s}  {'OOS_Sharpe':>10s}")
print(f"  {'-'*80}")

best_k_sharpe = 0
best_k = 10

for k in [3, 5, 7, 10, 15, 20]:
    r_tr = run_replay(ens, train_mkts, top_k=k, **base_kwargs)
    r_te = run_replay(ens, test_mkts, top_k=k, **base_kwargs)

    wins = sum(t.pnl for t in r_tr.trades if t.pnl > 0)
    losses = abs(sum(t.pnl for t in r_tr.trades if t.pnl <= 0))
    pf = wins / losses if losses > 0 else 999
    avg = r_tr.total_pnl / r_tr.n_trades if r_tr.n_trades > 0 else 0

    marker = " <--" if r_tr.sharpe > best_k_sharpe else ""
    if r_tr.sharpe > best_k_sharpe:
        best_k_sharpe = r_tr.sharpe
        best_k = k

    print(f"  {k:>5d} {r_tr.n_trades:>7d} {r_tr.sharpe:>7.3f} {r_tr.hit_rate:>5.1%} "
          f"${r_tr.total_pnl:>11,.2f} {r_tr.max_drawdown_pct:>5.1f}% "
          f"${avg:>7.2f} {pf:>5.2f}  {r_te.sharpe:>10.3f}{marker}")

print(f"\n  Best top_k by train Sharpe: {best_k}")

# ═══════════════════════════════════════
# SWEEP 2: Allocation % (sizing)
# ═══════════════════════════════════════
print("\n" + "=" * 90)
print(f"  SWEEP 2: ALLOCATION % PER TRADE (with top_k={best_k})")
print("=" * 90)

print(f"\n  {'alloc%':>6s} {'Trades':>7s} {'Sharpe':>7s} {'Hit%':>6s} {'PnL':>12s} {'MaxDD':>6s} "
      f"{'Final$':>10s}  {'OOS_Sharpe':>10s}")
print(f"  {'-'*80}")

best_alloc_sharpe = 0
best_alloc = 2.5

for alloc in [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]:
    r_tr = run_replay(ens, train_mkts, top_k=best_k, allocation_pct=alloc,
                      strategy="frac_in", bankroll=1000, sizing_mode="proportional",
                      contract_types=["B"])
    r_te = run_replay(ens, test_mkts, top_k=best_k, allocation_pct=alloc,
                      strategy="frac_in", bankroll=1000, sizing_mode="proportional",
                      contract_types=["B"])

    final = r_tr.equity_curve[-1] if r_tr.equity_curve else 1000

    marker = " <--" if r_tr.sharpe > best_alloc_sharpe else ""
    if r_tr.sharpe > best_alloc_sharpe:
        best_alloc_sharpe = r_tr.sharpe
        best_alloc = alloc

    print(f"  {alloc:>5.1f}% {r_tr.n_trades:>7d} {r_tr.sharpe:>7.3f} {r_tr.hit_rate:>5.1%} "
          f"${r_tr.total_pnl:>11,.2f} {r_tr.max_drawdown_pct:>5.1f}% "
          f"${final:>9,.2f}  {r_te.sharpe:>10.3f}{marker}")

print(f"\n  Best alloc by train Sharpe: {best_alloc}%")

# ═══════════════════════════════════════
# SWEEP 3: Minimum frac_in score threshold
# ═══════════════════════════════════════
print("\n" + "=" * 90)
print(f"  SWEEP 3: MINIMUM SCORE THRESHOLD (top_k={best_k}, alloc={best_alloc}%)")
print("=" * 90)

# We implement this by filtering the replay results by score
# Run full replay then filter
r_full_tr = run_replay(ens, train_mkts, top_k=50, allocation_pct=best_alloc,
                       strategy="frac_in", bankroll=1000, sizing_mode="proportional",
                       contract_types=["B"])

print(f"\n  Score distribution of all trades (train):")
scores = [t.score for t in r_full_tr.trades]
for pct in [0, 10, 25, 50, 75, 90, 100]:
    print(f"    P{pct}: {np.percentile(scores, pct):.3f}")

print(f"\n  {'min_score':>9s} {'Trades':>7s} {'Sharpe':>7s} {'Hit%':>6s} {'PnL':>12s} {'AvgPnL':>8s}")
print(f"  {'-'*55}")

for min_score in [0.00, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
    filtered = [t for t in r_full_tr.trades if t.score >= min_score]
    if not filtered:
        continue
    pnl = sum(t.pnl for t in filtered)
    hit = sum(1 for t in filtered if t.pnl > 0) / len(filtered)
    avg = pnl / len(filtered)

    daily = {}
    for t in filtered:
        daily[t.date] = daily.get(t.date, 0) + t.pnl
    dpnl = list(daily.values())
    sharpe = np.mean(dpnl) / np.std(dpnl) * np.sqrt(252) if len(dpnl) > 1 and np.std(dpnl) > 0 else 0

    print(f"  {min_score:>8.2f}  {len(filtered):>7d} {sharpe:>7.3f} {hit:>5.1%} "
          f"${pnl:>11,.2f} ${avg:>7.2f}")

# ═══════════════════════════════════════
# SWEEP 4: YES price filter
# ═══════════════════════════════════════
print("\n" + "=" * 90)
print(f"  SWEEP 4: YES PRICE FILTER RANGE")
print("=" * 90)

print(f"\n  {'Filter':>15s} {'Trades':>7s} {'Sharpe':>7s} {'Hit%':>6s} {'PnL':>12s}  {'OOS_Sharpe':>10s}")
print(f"  {'-'*65}")

for min_y, max_y, label in [
    (0.03, 0.90, "3c-90c (current)"),
    (0.03, 0.50, "3c-50c (cheap NO)"),
    (0.03, 0.30, "3c-30c (deep NO)"),
    (0.10, 0.50, "10c-50c"),
    (0.03, 0.70, "3c-70c"),
    (0.05, 0.90, "5c-90c"),
]:
    r_tr = run_replay(ens, train_mkts, top_k=best_k, allocation_pct=best_alloc,
                      strategy="frac_in", bankroll=1000, sizing_mode="proportional",
                      contract_types=["B"], min_yes_price=min_y, max_yes_price=max_y)
    r_te = run_replay(ens, test_mkts, top_k=best_k, allocation_pct=best_alloc,
                      strategy="frac_in", bankroll=1000, sizing_mode="proportional",
                      contract_types=["B"], min_yes_price=min_y, max_yes_price=max_y)

    print(f"  {label:>15s} {r_tr.n_trades:>7d} {r_tr.sharpe:>7.3f} {r_tr.hit_rate:>5.1%} "
          f"${r_tr.total_pnl:>11,.2f}  {r_te.sharpe:>10.3f}")

# ═══════════════════════════════════════
# FINAL: OPTIMAL CONFIG + OOS VERIFICATION
# ═══════════════════════════════════════
print("\n" + "=" * 90)
print("  OPTIMAL CONFIGURATION")
print("=" * 90)

opt_kwargs = dict(strategy="frac_in", bankroll=1000, sizing_mode="proportional",
                  allocation_pct=best_alloc, top_k=best_k, contract_types=["B"])

r_opt_tr = run_replay(ens, train_mkts, **opt_kwargs)
r_opt_te = run_replay(ens, test_mkts, **opt_kwargs)
r_opt_full = run_replay(ens, mkts_range, **opt_kwargs)
r_rand = run_replay(ens, mkts_range, strategy="random", bankroll=1000,
                    sizing_mode="proportional", allocation_pct=best_alloc,
                    top_k=best_k, contract_types=["B"])

print(f"""
  LOCKED PARAMETERS:
    top_k:          {best_k} trades per day
    allocation:     {best_alloc}% of equity per trade
    contract_type:  B (brackets only)
    score:          frac_in (descending)
    side:           NO only
    price filter:   3c-90c YES
    min_score:      0.00 (no threshold — ranking handles it)
    blacklist:      Seattle, Boston, Dallas, Las Vegas
    timing:         8-9pm ET evening before (D-1)

  TRAIN PERFORMANCE:
    Sharpe: {r_opt_tr.sharpe:.3f}  Hit: {r_opt_tr.hit_rate:.1%}  Trades: {r_opt_tr.n_trades}
    PnL: ${r_opt_tr.total_pnl:,.2f}  MaxDD: {r_opt_tr.max_drawdown_pct:.1f}%

  OOS PERFORMANCE:
    Sharpe: {r_opt_te.sharpe:.3f}  Hit: {r_opt_te.hit_rate:.1%}  Trades: {r_opt_te.n_trades}
    PnL: ${r_opt_te.total_pnl:,.2f}  MaxDD: {r_opt_te.max_drawdown_pct:.1f}%

  FULL SAMPLE:
    Sharpe: {r_opt_full.sharpe:.3f}  Hit: {r_opt_full.hit_rate:.1%}  Trades: {r_opt_full.n_trades}
    PnL: ${r_opt_full.total_pnl:,.2f}  MaxDD: {r_opt_full.max_drawdown_pct:.1f}%
    Final equity: ${r_opt_full.equity_curve[-1]:,.2f}

  RANDOM BASELINE (full sample):
    Sharpe: {r_rand.sharpe:.3f}  PnL: ${r_rand.total_pnl:,.2f}

  OOS/IS RATIO: {r_opt_te.sharpe / r_opt_tr.sharpe:.2f}
""")

# City breakdown for optimal config
cities = r_opt_full.city_breakdown()
print(f"  City performance (optimal config, full sample):")
print(f"  {'City':<18s} {'Trades':>6s} {'PnL':>12s} {'Hit%':>6s}")
print(f"  {'-'*46}")
for city, d in cities.items():
    print(f"  {city:<18s} {d['trades']:>6d} ${d['pnl']:>11.2f} {d['hit_rate']:>5.1%}")

# Save optimal config
config = {
    "top_k": best_k,
    "allocation_pct": best_alloc,
    "contract_types": ["B"],
    "min_yes_price": 0.03,
    "max_yes_price": 0.90,
    "min_score_threshold": 0.0,
    "city_blacklist": ["Seattle", "Boston", "Dallas", "Las Vegas"],
    "execution_time": "8-9pm ET D-1",
    "train_sharpe": r_opt_tr.sharpe,
    "oos_sharpe": r_opt_te.sharpe,
    "full_sharpe": r_opt_full.sharpe,
    "full_trades": r_opt_full.n_trades,
    "full_hit_rate": r_opt_full.hit_rate,
}
out = ROOT / "data" / "replay" / "optimal_config.json"
with open(out, "w") as f:
    json.dump(config, f, indent=2, default=str)
print(f"\n  Saved to {out}")
print("=" * 90)
