#!/usr/bin/env python3
"""Generate all backtest plots for the live strategy."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import date, timedelta
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")

from uwam.replay.engine import load_ensemble_data, load_settled_markets, run_replay

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "replay" / "plots"
OUT.mkdir(parents=True, exist_ok=True)

BANKROLL = 1000.0
ALLOC = 2.5

print("Loading data...")
ens = load_ensemble_data()
mkts = load_settled_markets()

print("Running frac_in V3 replay...")
r = run_replay(ens, mkts, strategy="frac_in", top_k=10, bankroll=BANKROLL,
               sizing_mode="proportional", allocation_pct=ALLOC, contract_types=["B"])

print("Running random baseline...")
r_rand = run_replay(ens, mkts, strategy="random", top_k=10, bankroll=BANKROLL,
                    sizing_mode="proportional", allocation_pct=ALLOC, contract_types=["B"])

# Build date arrays
trade_dates = sorted(set(t.date for t in r.trades))
date_to_idx = {d: i for i, d in enumerate(trade_dates)}

# Daily PnL series
daily_pnl = {}
daily_pnl_rand = {}
for t in r.trades:
    daily_pnl[t.date] = daily_pnl.get(t.date, 0) + t.pnl
for t in r_rand.trades:
    daily_pnl_rand[t.date] = daily_pnl_rand.get(t.date, 0) + t.pnl

dates = sorted(daily_pnl.keys())
pnls = [daily_pnl.get(d, 0) for d in dates]
pnls_rand = [daily_pnl_rand.get(d, 0) for d in dates]

eq = np.array(r.equity_curve)
eq_rand = np.array(r_rand.equity_curve)

# ════════════════════════════════════════════
# PLOT 1: Equity Curve + Path
# ════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(14, 7))
ax.plot(eq, color="#2196F3", linewidth=1.5, label=f"frac_in V3 (S={r.sharpe:.2f})")
ax.plot(eq_rand, color="#999999", linewidth=1.0, alpha=0.7, label=f"Random NO (S={r_rand.sharpe:.2f})")
ax.axhline(BANKROLL, color="black", linestyle="--", alpha=0.3)
ax.fill_between(range(len(eq)), BANKROLL, eq, where=eq >= BANKROLL, alpha=0.1, color="#2196F3")
ax.fill_between(range(len(eq)), BANKROLL, eq, where=eq < BANKROLL, alpha=0.1, color="red")
ax.set_yscale("log")
ax.set_ylabel("Equity ($, log scale)")
ax.set_xlabel("Trading Day")
ax.set_title(f"UWAM frac_in V3 — Equity Curve\n$1K → ${eq[-1]:,.0f} ({(eq[-1]/BANKROLL-1)*100:.0f}% return, {len(dates)} days)")
ax.legend(loc="upper left")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / "01_equity_curve.png", dpi=150)
plt.close()
print("  01_equity_curve.png")

# ════════════════════════════════════════════
# PLOT 2: Drawdown
# ════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(14, 5))
peak = np.maximum.accumulate(eq)
dd = (peak - eq) / np.where(peak > 0, peak, 1) * 100
ax.fill_between(range(len(dd)), dd, alpha=0.4, color="#F44336")
ax.plot(dd, color="#F44336", linewidth=0.8)
ax.set_ylabel("Drawdown (%)")
ax.set_xlabel("Trading Day")
ax.set_title(f"Drawdown — Max: {dd.max():.1f}%")
ax.invert_yaxis()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / "02_drawdown.png", dpi=150)
plt.close()
print("  02_drawdown.png")

# ════════════════════════════════════════════
# PLOT 3: Monthly Returns Heatmap
# ════════════════════════════════════════════
monthly = {}
for t in r.trades:
    key = (t.date.year, t.date.month)
    monthly[key] = monthly.get(key, 0) + t.pnl

years = sorted(set(k[0] for k in monthly))
months = list(range(1, 13))
month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

data = np.full((len(years), 12), np.nan)
for (y, m), pnl in monthly.items():
    yi = years.index(y)
    data[yi, m-1] = pnl

fig, ax = plt.subplots(figsize=(14, 4))
vmax = max(abs(np.nanmin(data)), abs(np.nanmax(data)))
im = ax.imshow(data, cmap="RdYlGn", aspect="auto", vmin=-vmax, vmax=vmax)
ax.set_xticks(range(12))
ax.set_xticklabels(month_names)
ax.set_yticks(range(len(years)))
ax.set_yticklabels(years)
for yi in range(len(years)):
    for mi in range(12):
        v = data[yi, mi]
        if not np.isnan(v):
            ax.text(mi, yi, f"${v:.0f}", ha="center", va="center", fontsize=8,
                    color="black" if abs(v) < vmax*0.6 else "white")
plt.colorbar(im, ax=ax, label="PnL ($)")
ax.set_title("Monthly PnL Heatmap")
plt.tight_layout()
plt.savefig(OUT / "03_monthly_returns.png", dpi=150)
plt.close()
print("  03_monthly_returns.png")

# ════════════════════════════════════════════
# PLOT 4: City PnL Breakdown
# ════════════════════════════════════════════
cities = r.city_breakdown()
city_names = list(cities.keys())
city_pnls = [cities[c]["pnl"] for c in city_names]
colors = ["#4CAF50" if p > 0 else "#F44336" for p in city_pnls]

fig, ax = plt.subplots(figsize=(12, 6))
bars = ax.barh(city_names, city_pnls, color=colors, edgecolor="white")
ax.set_xlabel("PnL ($)")
ax.set_title("PnL by City")
ax.axvline(0, color="black", linewidth=0.5)
for bar, pnl in zip(bars, city_pnls):
    ax.text(pnl + (50 if pnl > 0 else -50), bar.get_y() + bar.get_height()/2,
            f"${pnl:,.0f}", va="center", ha="left" if pnl > 0 else "right", fontsize=9)
ax.grid(True, alpha=0.3, axis="x")
plt.tight_layout()
plt.savefig(OUT / "04_city_pnl.png", dpi=150)
plt.close()
print("  04_city_pnl.png")

# ════════════════════════════════════════════
# PLOT 5: Price Bucket Breakdown
# ════════════════════════════════════════════
buckets = r.bucket_breakdown()
bucket_order = ["<15c", "15-30c", "30-50c", "50-70c", "70c+"]
bucket_pnls = [buckets.get(b, {}).get("pnl", 0) for b in bucket_order]
bucket_trades = [buckets.get(b, {}).get("trades", 0) for b in bucket_order]
bucket_hits = [buckets.get(b, {}).get("hit_rate", 0) for b in bucket_order]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

colors_b = ["#4CAF50" if p > 0 else "#F44336" for p in bucket_pnls]
ax1.bar(bucket_order, bucket_pnls, color=colors_b, edgecolor="white")
ax1.set_ylabel("PnL ($)")
ax1.set_title("PnL by YES Price Bucket")
ax1.axhline(0, color="black", linewidth=0.5)
for i, (p, n) in enumerate(zip(bucket_pnls, bucket_trades)):
    ax1.text(i, p + (200 if p > 0 else -200), f"${p:,.0f}\n({n} trades)",
             ha="center", va="bottom" if p > 0 else "top", fontsize=9)
ax1.grid(True, alpha=0.3, axis="y")

ax2.bar(bucket_order, [h*100 for h in bucket_hits], color="#2196F3", edgecolor="white")
ax2.set_ylabel("Hit Rate (%)")
ax2.set_title("Hit Rate by YES Price Bucket")
ax2.axhline(77.6, color="red", linestyle="--", alpha=0.5, label="Overall avg")
for i, h in enumerate(bucket_hits):
    ax2.text(i, h*100+1, f"{h:.0%}", ha="center", fontsize=10)
ax2.legend()
ax2.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(OUT / "05_price_buckets.png", dpi=150)
plt.close()
print("  05_price_buckets.png")

# ════════════════════════════════════════════
# PLOT 6: Rolling Sharpe (60-day)
# ════════════════════════════════════════════
pnl_arr = np.array(pnls)
window = 60
rolling_sharpe = []
for i in range(window, len(pnl_arr)):
    chunk = pnl_arr[i-window:i]
    if np.std(chunk) > 0:
        rolling_sharpe.append(np.mean(chunk) / np.std(chunk) * np.sqrt(252))
    else:
        rolling_sharpe.append(0)

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(range(window, len(pnl_arr)), rolling_sharpe, color="#2196F3", linewidth=1.2)
ax.axhline(0, color="black", linewidth=0.5)
ax.axhline(r.sharpe, color="red", linestyle="--", alpha=0.5, label=f"Full-sample: {r.sharpe:.2f}")
ax.fill_between(range(window, len(pnl_arr)), 0, rolling_sharpe,
                where=np.array(rolling_sharpe) > 0, alpha=0.2, color="#4CAF50")
ax.fill_between(range(window, len(pnl_arr)), 0, rolling_sharpe,
                where=np.array(rolling_sharpe) <= 0, alpha=0.2, color="#F44336")
ax.set_ylabel("Rolling 60-day Sharpe (annualized)")
ax.set_xlabel("Trading Day")
ax.set_title("Rolling Sharpe Ratio")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / "06_rolling_sharpe.png", dpi=150)
plt.close()
print("  06_rolling_sharpe.png")

# ════════════════════════════════════════════
# PLOT 7: Monte Carlo Simulation
# ════════════════════════════════════════════
n_sims = 500
n_days = len(pnls)
rng = np.random.RandomState(42)

fig, ax = plt.subplots(figsize=(14, 7))

# Simulate by resampling daily PnLs with replacement
mc_finals = []
for sim in range(n_sims):
    shuffled = rng.choice(pnl_arr, size=n_days, replace=True)
    mc_eq = BANKROLL + np.cumsum(shuffled)
    mc_finals.append(mc_eq[-1])
    if sim < 100:
        ax.plot(mc_eq, color="#2196F3", alpha=0.03, linewidth=0.5)

# Plot actual
ax.plot(eq[:n_days], color="#FF5722", linewidth=2.5, label="Actual", zorder=10)

# Percentiles
mc_finals = np.array(mc_finals)
p5 = np.percentile(mc_finals, 5)
p25 = np.percentile(mc_finals, 25)
p50 = np.percentile(mc_finals, 50)
p75 = np.percentile(mc_finals, 75)
p95 = np.percentile(mc_finals, 95)

ax.axhline(BANKROLL, color="black", linestyle="--", alpha=0.3)
ax.set_ylabel("Equity ($)")
ax.set_xlabel("Trading Day")
ax.set_title(f"Monte Carlo — {n_sims} Simulations (resampled daily PnL)\n"
             f"P5=${p5:,.0f}  P25=${p25:,.0f}  P50=${p50:,.0f}  P75=${p75:,.0f}  P95=${p95:,.0f}")
ax.legend(loc="upper left")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / "07_monte_carlo.png", dpi=150)
plt.close()
print("  07_monte_carlo.png")

# ════════════════════════════════════════════
# PLOT 8: PnL Distribution
# ════════════════════════════════════════════
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Per-trade PnL
trade_pnls = [t.pnl for t in r.trades]
ax1.hist(trade_pnls, bins=80, color="#2196F3", edgecolor="white", alpha=0.8)
ax1.axvline(0, color="black", linewidth=1)
ax1.axvline(np.mean(trade_pnls), color="red", linestyle="--", label=f"Mean: ${np.mean(trade_pnls):.2f}")
ax1.set_xlabel("PnL per Trade ($)")
ax1.set_ylabel("Count")
ax1.set_title(f"Per-Trade PnL Distribution (n={len(trade_pnls)})")
ax1.legend()

# Daily PnL
ax2.hist(pnls, bins=60, color="#4CAF50", edgecolor="white", alpha=0.8)
ax2.axvline(0, color="black", linewidth=1)
ax2.axvline(np.mean(pnls), color="red", linestyle="--", label=f"Mean: ${np.mean(pnls):.2f}")
ax2.set_xlabel("Daily PnL ($)")
ax2.set_ylabel("Count")
ax2.set_title(f"Daily PnL Distribution (n={len(pnls)})")
ax2.legend()

plt.tight_layout()
plt.savefig(OUT / "08_pnl_distribution.png", dpi=150)
plt.close()
print("  08_pnl_distribution.png")

# ════════════════════════════════════════════
# PLOT 9: Win/Loss Streaks
# ════════════════════════════════════════════
wins = [1 if p > 0 else 0 for p in pnls]
streaks = []
current = 0
current_type = None
for w in wins:
    if w == current_type:
        current += 1
    else:
        if current_type is not None:
            streaks.append((current_type, current))
        current_type = w
        current = 1
if current_type is not None:
    streaks.append((current_type, current))

win_streaks = [s for t, s in streaks if t == 1]
loss_streaks = [s for t, s in streaks if t == 0]

fig, ax = plt.subplots(figsize=(12, 5))
ax.hist(win_streaks, bins=range(1, max(win_streaks)+2), color="#4CAF50", alpha=0.7,
        label=f"Win streaks (max={max(win_streaks)})", edgecolor="white")
ax.hist(loss_streaks, bins=range(1, max(loss_streaks)+2), color="#F44336", alpha=0.7,
        label=f"Loss streaks (max={max(loss_streaks)})", edgecolor="white")
ax.set_xlabel("Streak Length (days)")
ax.set_ylabel("Count")
ax.set_title("Win/Loss Streak Distribution")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / "09_streaks.png", dpi=150)
plt.close()
print("  09_streaks.png")

# Summary stats
print(f"\n{'='*60}")
print(f"  BACKTEST SUMMARY — frac_in V3, 2.5% compounding, B-only")
print(f"{'='*60}")
print(f"  Trades: {r.n_trades}  |  Days: {len(dates)}")
print(f"  PnL: ${r.total_pnl:,.2f}  |  Sharpe: {r.sharpe:.3f}")
print(f"  Hit Rate: {r.hit_rate:.1%}  |  Max DD: {r.max_drawdown_pct:.1f}%")
print(f"  Final Equity: ${eq[-1]:,.2f}")
print(f"  MC P5/P50/P95: ${p5:,.0f} / ${p50:,.0f} / ${p95:,.0f}")
print(f"  Max Win Streak: {max(win_streaks)} days")
print(f"  Max Loss Streak: {max(loss_streaks)} days")
print(f"  Avg Win: ${r.avg_win:.2f}  |  Avg Loss: ${r.avg_loss:.2f}")
print(f"  Profit Factor: {sum(t.pnl for t in r.trades if t.pnl>0) / abs(sum(t.pnl for t in r.trades if t.pnl<=0)):.2f}")
print(f"{'='*60}")
print(f"\n  9 plots saved to {OUT}/")
