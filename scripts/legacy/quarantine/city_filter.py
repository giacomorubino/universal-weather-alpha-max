#!/usr/bin/env python3
"""Determine city blacklist from replay evidence."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uwam.replay.engine import load_ensemble_data, load_settled_markets, run_replay

ens = load_ensemble_data()
mkts = load_settled_markets()

r = run_replay(ens, mkts, strategy="frac_in", top_k=10, bankroll=1000,
               sizing_mode="proportional", allocation_pct=2.5, contract_types=["B"])

cities = r.city_breakdown()

print(f"{'City':<18s} {'Trades':>6s} {'PnL':>12s} {'Hit%':>6s}  {'Verdict':<10s}")
print("-" * 58)
exclude = []
keep = []
for city, d in cities.items():
    verdict = "KEEP" if d["pnl"] > 0 else "EXCLUDE"
    if d["pnl"] <= 0:
        exclude.append(city)
    else:
        keep.append(city)
    print(f"  {city:<18s} {d['trades']:>6d} ${d['pnl']:>11.2f} {d['hit_rate']:>5.1%}  {verdict}")

print(f"\nEXCLUDE ({len(exclude)}): {exclude}")
print(f"KEEP ({len(keep)}): {keep}")

# Show what the config blacklist should be
print(f"\nFor strategy.py city_blacklist:")
print(f"  city_blacklist: list[str] = {exclude}")
