#!/usr/bin/env python3
"""City-by-city ranking over past 3 months with monthly breakdown."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from datetime import date
from uwam.replay.engine import load_ensemble_data, load_settled_markets, run_replay

ens = load_ensemble_data()
mkts = load_settled_markets()

r = run_replay(ens, mkts, strategy="frac_in", top_k=10, bankroll=1000,
               sizing_mode="proportional", allocation_pct=2.5, contract_types=["B"])

# Last 3 months = Dec 2025, Jan 2026, Feb 2026 (+ partial Mar)
cutoff = date(2025, 12, 1)
recent_trades = [t for t in r.trades if t.date >= cutoff]

# Collect per city per month
city_monthly = {}
for t in recent_trades:
    key = (t.city, t.date.year, t.date.month)
    if t.city not in city_monthly:
        city_monthly[t.city] = {}
    ym = (t.date.year, t.date.month)
    if ym not in city_monthly[t.city]:
        city_monthly[t.city][ym] = {"pnl": 0, "trades": 0, "wins": 0}
    city_monthly[t.city][ym]["pnl"] += t.pnl
    city_monthly[t.city][ym]["trades"] += 1
    if t.pnl > 0:
        city_monthly[t.city][ym]["wins"] += 1

# Total per city
city_totals = {}
for city, months in city_monthly.items():
    total_pnl = sum(m["pnl"] for m in months.values())
    total_trades = sum(m["trades"] for m in months.values())
    total_wins = sum(m["wins"] for m in months.values())
    city_totals[city] = {
        "pnl": total_pnl,
        "trades": total_trades,
        "hit": total_wins / total_trades if total_trades > 0 else 0,
    }

# Sort by PnL
ranked = sorted(city_totals.keys(), key=lambda c: city_totals[c]["pnl"], reverse=True)

# Get all months in range
all_months = sorted(set(ym for months in city_monthly.values() for ym in months))
month_names = {(2025, 12): "Dec25", (2026, 1): "Jan26", (2026, 2): "Feb26", (2026, 3): "Mar26"}

print("=" * 110)
print("  CITY PERFORMANCE RANKING — Last 3 Months (Dec 2025 - Mar 2026)")
print("=" * 110)
print()

# Header
mhdr = "".join(f"  {month_names.get(m, f'{m[0]}-{m[1]}'):>8s}" for m in all_months)
print(f"  {'#':>2s}  {'City':<18s} {'Total':>10s} {'Trades':>6s} {'Hit%':>6s}{mhdr}")
print(f"  {'-' * (52 + 10 * len(all_months))}")

for rank, city in enumerate(ranked):
    t = city_totals[city]
    month_cells = ""
    for m in all_months:
        if m in city_monthly[city]:
            d = city_monthly[city][m]
            month_cells += f"  ${d['pnl']:>7.0f}"
        else:
            month_cells += f"  {'—':>8s}"

    marker = ""
    if city in ["Seattle", "Boston", "Chicago", "Dallas", "Las Vegas"]:
        marker = " [BL]"

    print(f"  {rank+1:>2d}  {city+marker:<18s} ${t['pnl']:>9.2f} {t['trades']:>6d} {t['hit']:>5.1%}{month_cells}")

# Summary
total_pnl = sum(t["pnl"] for t in city_totals.values())
total_trades = sum(t["trades"] for t in city_totals.values())
print(f"  {'-' * (52 + 10 * len(all_months))}")
print(f"      {'TOTAL':<18s} ${total_pnl:>9.2f} {total_trades:>6d}")

# Monthly totals
print()
print("  Monthly totals across all cities:")
for m in all_months:
    m_pnl = sum(city_monthly[c].get(m, {}).get("pnl", 0) for c in city_monthly)
    m_trades = sum(city_monthly[c].get(m, {}).get("trades", 0) for c in city_monthly)
    m_wins = sum(city_monthly[c].get(m, {}).get("wins", 0) for c in city_monthly)
    hit = m_wins / m_trades if m_trades > 0 else 0
    print(f"    {month_names.get(m, str(m)):<8s} {m_trades:>5d} trades  ${m_pnl:>10.2f}  {hit:.1%} hit")

# Blacklisted cities recent performance
print()
print("=" * 110)
print("  BLACKLISTED CITIES — Should any come back?")
print("=" * 110)
bl = ["Seattle", "Boston", "Chicago", "Dallas", "Las Vegas"]
for city in bl:
    if city in city_totals:
        t = city_totals[city]
        verdict = "CONSIDER REINSTATING" if t["pnl"] > 50 else "KEEP EXCLUDED"
        print(f"  {city:<15s} 3mo PnL: ${t['pnl']:>9.2f}  {t['trades']:>4d} trades  {t['hit']:>5.1%} hit  -> {verdict}")
    else:
        print(f"  {city:<15s} No trades in last 3 months")

print("=" * 110)
