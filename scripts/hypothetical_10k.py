#!/usr/bin/env python3
"""$10K hypothetical backtest with PnL + equity plots."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from uwam.replay.engine import load_ensemble_data, load_settled_markets, run_replay

ens = load_ensemble_data()
mkts = load_settled_markets()

r = run_replay(ens, mkts, strategy="frac_in", top_k=10, bankroll=10000,
               sizing_mode="proportional", allocation_pct=2.5, contract_types=["B"])

# Build daily PnL
daily_pnl = {}
for t in r.trades:
    daily_pnl[t.date] = daily_pnl.get(t.date, 0) + t.pnl
dates = sorted(daily_pnl.keys())
pnls = np.array([daily_pnl[d] for d in dates])
eq = np.array(r.equity_curve)

ret = (eq[-1] / 10000 - 1) * 100
print(f"Bankroll: $10,000")
print(f"Trades: {r.n_trades}  Sharpe: {r.sharpe:.3f}  Hit: {r.hit_rate:.1%}")
print(f"Total PnL: ${r.total_pnl:,.2f}")
print(f"Final Equity: ${eq[-1]:,.2f}")
print(f"Return: {ret:.0f}%")
print(f"MaxDD: {r.max_drawdown_pct:.1f}%")
print(f"Avg daily PnL: ${np.mean(pnls):,.2f}")
print(f"Daily PnL std: ${np.std(pnls):,.2f}")
print(f"Best day: ${np.max(pnls):,.2f}")
print(f"Worst day: ${np.min(pnls):,.2f}")
print(f"Positive days: {np.sum(pnls > 0)}/{len(pnls)} ({np.mean(pnls > 0)*100:.0f}%)")

out = Path(__file__).resolve().parents[1] / "data" / "replay" / "plots"
out.mkdir(parents=True, exist_ok=True)

fig, axes = plt.subplots(3, 1, figsize=(16, 14), gridspec_kw={"height_ratios": [2, 1, 1]})

# 1. Cumulative equity (log scale)
ax = axes[0]
ax.plot(eq, color="#2196F3", linewidth=1.5)
ax.axhline(10000, color="black", linestyle="--", alpha=0.3, label="$10K start")
ax.fill_between(range(len(eq)), 10000, eq, where=eq >= 10000, alpha=0.08, color="#4CAF50")
ax.fill_between(range(len(eq)), 10000, eq, where=eq < 10000, alpha=0.08, color="#F44336")
ax.set_ylabel("Equity ($, log scale)")
title_line2 = (f"Sharpe {r.sharpe:.2f} | {r.hit_rate:.0%} Hit | "
               f"PnL {r.total_pnl:,.0f} | DD {r.max_drawdown_pct:.0f}% | "
               f"Final {eq[-1]:,.0f}")
ax.set_title(f"10K Hypothetical — frac_in V3, 2.5% Compounding, B-only\n{title_line2}")
ax.set_yscale("log")
ax.grid(True, alpha=0.3)
ax.legend(loc="upper left")

# 2. Daily PnL bars
ax2 = axes[1]
colors = ["#4CAF50" if p > 0 else "#F44336" for p in pnls]
ax2.bar(range(len(pnls)), pnls, color=colors, width=1.0, edgecolor="none", alpha=0.7)
ax2.axhline(0, color="black", linewidth=0.5)
ax2.axhline(np.mean(pnls), color="#2196F3", linestyle="--", alpha=0.6,
            label=f"Mean: {np.mean(pnls):,.0f}/day")
ax2.set_ylabel("Daily PnL ($)")
ax2.legend(loc="upper left")
ax2.grid(True, alpha=0.3)

# 3. Drawdown
ax3 = axes[2]
peak = np.maximum.accumulate(eq)
dd = (peak - eq) / np.where(peak > 0, peak, 1) * 100
ax3.fill_between(range(len(dd)), dd, alpha=0.4, color="#F44336")
ax3.plot(dd, color="#F44336", linewidth=0.8)
ax3.set_ylabel("Drawdown (%)")
ax3.set_xlabel(f"Trading Day (total {len(dates)} days, Apr 2024 — Mar 2026)")
ax3.invert_yaxis()
ax3.grid(True, alpha=0.3)

plt.tight_layout()
path = out / "10k_hypothetical.png"
plt.savefig(path, dpi=150)
plt.close()
print(f"\nSaved to {path}")
