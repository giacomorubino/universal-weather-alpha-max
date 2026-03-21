#!/usr/bin/env python3
"""Deep dive into Chicago performance over time."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from datetime import date
from uwam.replay.engine import load_ensemble_data, load_settled_markets, run_replay

ens = load_ensemble_data()
mkts = load_settled_markets()

# Run full replay to get Chicago trades
r = run_replay(ens, mkts, strategy="frac_in", top_k=10, bankroll=1000,
               sizing_mode="proportional", allocation_pct=2.5, contract_types=["B"])

chi_trades = [t for t in r.trades if t.city == "Chicago"]
chi_trades.sort(key=lambda t: t.date)

if not chi_trades:
    print("No Chicago trades found")
    sys.exit()

print(f"Chicago: {len(chi_trades)} total trades")
print(f"Date range: {chi_trades[0].date} to {chi_trades[-1].date}")

# Split into time periods
cutoffs = [
    ("Full sample", None, None),
    ("2024 Q2 (Apr-Jun)", date(2024, 4, 1), date(2024, 6, 30)),
    ("2024 Q3 (Jul-Sep)", date(2024, 7, 1), date(2024, 9, 30)),
    ("2024 Q4 (Oct-Dec)", date(2024, 10, 1), date(2024, 12, 31)),
    ("2025 Q1 (Jan-Mar)", date(2025, 1, 1), date(2025, 3, 31)),
    ("2025 Q2 (Apr-Jun)", date(2025, 4, 1), date(2025, 6, 30)),
    ("2025 Q3 (Jul-Sep)", date(2025, 7, 1), date(2025, 9, 30)),
    ("2025 Q4 (Oct-Dec)", date(2025, 10, 1), date(2025, 12, 31)),
    ("2026 Q1 (Jan-Mar)", date(2026, 1, 1), date(2026, 3, 31)),
    # Rolling windows
    ("Last 3 months", date(2025, 12, 9), None),
    ("Last 6 months", date(2025, 9, 9), None),
    ("Last 12 months", date(2025, 3, 9), None),
    ("Older than 12 months", None, date(2025, 3, 9)),
]

print()
print("=" * 85)
print("  CHICAGO PERFORMANCE BY TIME PERIOD")
print("=" * 85)
print(f"  {'Period':<28s} {'Trades':>6s} {'PnL':>10s} {'Hit%':>6s} {'AvgPnL':>8s} {'Wins':>5s} {'Loss':>5s}")
print(f"  {'-'*73}")

for name, start, end in cutoffs:
    trades = chi_trades
    if start:
        trades = [t for t in trades if t.date >= start]
    if end:
        trades = [t for t in trades if t.date <= end]

    if not trades:
        print(f"  {name:<28s} {'—':>6s}")
        continue

    pnl = sum(t.pnl for t in trades)
    wins = sum(1 for t in trades if t.pnl > 0)
    losses = len(trades) - wins
    hit = wins / len(trades) if trades else 0
    avg = pnl / len(trades) if trades else 0

    marker = ""
    if pnl > 0:
        marker = " +"
    elif pnl < -50:
        marker = " **"

    print(f"  {name:<28s} {len(trades):>6d} ${pnl:>9.2f} {hit:>5.1%} ${avg:>7.2f} {wins:>5d} {losses:>5d}{marker}")

# Monthly breakdown
print()
print("=" * 85)
print("  CHICAGO MONTHLY PNL")
print("=" * 85)

monthly = {}
for t in chi_trades:
    key = (t.date.year, t.date.month)
    if key not in monthly:
        monthly[key] = {"pnl": 0, "trades": 0, "wins": 0}
    monthly[key]["pnl"] += t.pnl
    monthly[key]["trades"] += 1
    if t.pnl > 0:
        monthly[key]["wins"] += 1

month_names = ["", "Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

print(f"  {'Month':<12s} {'Trades':>6s} {'PnL':>10s} {'Hit%':>6s}")
print(f"  {'-'*38}")

cumulative = 0
for key in sorted(monthly.keys()):
    d = monthly[key]
    hit = d["wins"] / d["trades"] if d["trades"] > 0 else 0
    cumulative += d["pnl"]
    bar = "+" * int(max(0, d["pnl"]) / 20) + "-" * int(max(0, -d["pnl"]) / 20)
    print(f"  {key[0]}-{month_names[key[1]]:<4s}     {d['trades']:>6d} ${d['pnl']:>9.2f} {hit:>5.1%}  {bar}")

print(f"\n  Cumulative: ${cumulative:.2f}")

# Compare to other blacklisted cities
print()
print("=" * 85)
print("  ALL BLACKLISTED CITIES — RECENT vs OLD")
print("=" * 85)

blacklisted = ["Chicago", "Seattle", "Boston", "Dallas", "Las Vegas"]
cutoff_12m = date(2025, 3, 9)

print(f"  {'City':<15s} {'Old PnL':>10s} {'Old#':>5s} {'Recent PnL':>12s} {'Rec#':>5s} {'Trend':<10s}")
print(f"  {'-'*60}")

for city in blacklisted:
    city_trades = [t for t in r.trades if t.city == city]
    old = [t for t in city_trades if t.date < cutoff_12m]
    recent = [t for t in city_trades if t.date >= cutoff_12m]

    old_pnl = sum(t.pnl for t in old)
    rec_pnl = sum(t.pnl for t in recent)

    if rec_pnl > 0 and old_pnl < 0:
        trend = "IMPROVING"
    elif rec_pnl > old_pnl:
        trend = "better"
    else:
        trend = "still bad"

    print(f"  {city:<15s} ${old_pnl:>9.2f} {len(old):>5d} ${rec_pnl:>11.2f} {len(recent):>5d} {trend}")

print("=" * 85)
