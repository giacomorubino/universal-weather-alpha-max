#!/usr/bin/env python3
"""Run historical replay with proportional compounding sizing + equity curve.

Usage (WSL):
    python scripts/run_replay.py
    python scripts/run_replay.py --bankroll 1000 --alloc 2.5
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")
ROOT = Path(__file__).resolve().parents[1]


def print_result(name, r):
    print(f"\n{'=' * 75}")
    print(f"  {name}")
    print(f"{'=' * 75}")
    print(f"  Trades:         {r.n_trades}")
    print(f"  Dates:          {r.n_dates}")
    print(f"  Total PnL:      ${r.total_pnl:,.2f}")
    print(f"  Sharpe:         {r.sharpe:.3f}")
    print(f"  Hit Rate:       {r.hit_rate:.1%}")
    print(f"  Avg Win:        ${r.avg_win:.2f}")
    print(f"  Avg Loss:       ${r.avg_loss:.2f}")
    print(f"  Max DD:         {r.max_drawdown_pct:.1f}%")
    if r.equity_curve:
        print(f"  Final Equity:   ${r.equity_curve[-1]:,.2f}")
        print(f"  Return:         {(r.equity_curve[-1] / r.bankroll - 1) * 100:.1f}%")

    cities = r.city_breakdown()
    print(f"\n  {'City':<16s} {'Trades':>6s} {'PnL':>12s} {'Hit%':>6s} {'AvgPnL':>8s}")
    print(f"  {'-'*52}")
    for city, d in cities.items():
        avg = d["pnl"] / d["trades"] if d["trades"] > 0 else 0
        print(f"  {city:<16s} {d['trades']:>6d} ${d['pnl']:>11.2f} {d['hit_rate']:>5.1%} ${avg:>7.2f}")

    buckets = r.bucket_breakdown()
    print(f"\n  {'Bucket':<10s} {'Trades':>6s} {'PnL':>12s} {'Hit%':>6s}")
    print(f"  {'-'*38}")
    for b in ["<15c", "15-30c", "30-50c", "50-70c", "70c+"]:
        if b in buckets:
            d = buckets[b]
            print(f"  {b:<10s} {d['trades']:>6d} ${d['pnl']:>11.2f} {d['hit_rate']:>5.1%}")


def plot_equity(results, output_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={"height_ratios": [3, 1]})

    ax = axes[0]
    colors = {"frac_in V3 (2.5%, compounding)": "#2196F3",
              "Random NO (2.5%, compounding)": "#999999",
              "frac_in V3 (fixed $25)": "#FF9800"}

    for name, r in results.items():
        color = colors.get(name, "#333333")
        ax.plot(r.equity_curve, label=f"{name} (S={r.sharpe:.2f}, HR={r.hit_rate:.0%})",
                color=color, linewidth=1.5)

    ax.set_ylabel("Equity ($)")
    ax.set_title("UWAM frac_in V3 Replay — B-only, All Cities, 708 days")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_yscale("log")

    ax2 = axes[1]
    for name, r in results.items():
        eq = np.array(r.equity_curve)
        peak = np.maximum.accumulate(eq)
        dd = (peak - eq) / np.where(peak > 0, peak, 1) * 100
        color = colors.get(name, "#333333")
        ax2.fill_between(range(len(dd)), dd, alpha=0.3, color=color)
        ax2.plot(dd, color=color, linewidth=0.8)

    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Trading Day")
    ax2.invert_yaxis()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"\n  Equity curve saved to {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bankroll", type=float, default=1000.0)
    parser.add_argument("--alloc", type=float, default=2.5, help="Percent of equity per trade")
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    from uwam.replay.engine import load_ensemble_data, load_settled_markets, run_replay

    print("Loading data...")
    ensemble_data = load_ensemble_data()
    markets = load_settled_markets()
    print(f"  {len(ensemble_data)} cities, {len(markets)} settled contracts")

    results = {}

    # 1. frac_in V3, proportional compounding, all cities
    print(f"\nRunning frac_in V3 ({args.alloc}%, compounding, all cities, B-only)...")
    r1 = run_replay(
        ensemble_data, markets,
        strategy="frac_in", top_k=args.top_k,
        bankroll=args.bankroll,
        sizing_mode="proportional", allocation_pct=args.alloc,
        contract_types=["B"],
    )
    results[f"frac_in V3 ({args.alloc}%, compounding)"] = r1
    print_result(f"frac_in V3 — {args.alloc}% compounding, all cities, B-only", r1)

    # 2. Random baseline, same sizing
    print(f"\nRunning random NO ({args.alloc}%, compounding, B-only)...")
    r2 = run_replay(
        ensemble_data, markets,
        strategy="random", top_k=args.top_k,
        bankroll=args.bankroll,
        sizing_mode="proportional", allocation_pct=args.alloc,
        contract_types=["B"],
    )
    results[f"Random NO ({args.alloc}%, compounding)"] = r2
    print_result(f"Random NO — {args.alloc}% compounding, B-only", r2)

    # 3. Fixed $25 for comparison
    print("\nRunning frac_in V3 (fixed $25, all cities, B-only)...")
    r3 = run_replay(
        ensemble_data, markets,
        strategy="frac_in", top_k=args.top_k,
        bankroll=args.bankroll,
        sizing_mode="fixed", fixed_notional=25.0,
        contract_types=["B"],
    )
    results["frac_in V3 (fixed $25)"] = r3
    print_result("frac_in V3 — fixed $25, all cities, B-only", r3)

    # Summary
    print(f"\n{'=' * 75}")
    print(f"  SUMMARY")
    print(f"{'=' * 75}")
    print(f"  {'Strategy':<35s} {'Trades':>7s} {'Sharpe':>7s} {'Hit%':>6s} "
          f"{'PnL':>12s} {'MaxDD':>6s} {'Final$':>12s}")
    print(f"  {'-'*90}")
    for name, r in results.items():
        print(f"  {name:<35s} {r.n_trades:>7d} {r.sharpe:>7.3f} {r.hit_rate:>5.1%} "
              f"${r.total_pnl:>11,.2f} {r.max_drawdown_pct:>5.1f}% ${r.equity_curve[-1]:>11,.2f}")

    # Plot + save
    out_dir = ROOT / "data" / "replay"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_equity(results, out_dir / "equity_curve.png")

    summary = {}
    for name, r in results.items():
        summary[name] = {
            "trades": r.n_trades, "sharpe": r.sharpe,
            "hit_rate": r.hit_rate, "pnl": r.total_pnl,
            "max_dd_pct": r.max_drawdown_pct,
            "final_equity": r.equity_curve[-1] if r.equity_curve else r.bankroll,
            "cities": r.city_breakdown(),
            "buckets": r.bucket_breakdown(),
        }
    with open(out_dir / "replay_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    # Open plot
    import subprocess
    try:
        win_path = str(out_dir / "equity_curve.png").replace("/mnt/c/", "C:\\").replace("/", "\\")
        subprocess.Popen(["cmd.exe", "/c", "start", "", win_path],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass


if __name__ == "__main__":
    main()
