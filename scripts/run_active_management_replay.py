#!/usr/bin/env python3
"""Run the active management replay — test whether management adds value.

Compares four variants:
  A. baseline — hold to settlement
  B. pm_am — PM→AM supersession
  C. pm_am_intraday — adds simulated intraday revaluation
  D. full_active — adds observation overrides

Usage (WSL):
    python scripts/run_active_management_replay.py
    python scripts/run_active_management_replay.py --variants baseline pm_am
    python scripts/run_active_management_replay.py --output reports/am_replay_results.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uwam.replay.active_management_replay import (
    run_active_management_replay,
    print_replay_comparison,
)


def main():
    parser = argparse.ArgumentParser(
        description="Active Management Replay — test management value",
    )
    parser.add_argument("--variants", nargs="+",
                        default=["baseline", "pm_am", "pm_am_intraday", "full_active"],
                        help="Which variants to run")
    parser.add_argument("--top-k", type=int, default=10, help="Max trades per day")
    parser.add_argument("--bankroll", type=float, default=1000.0)
    parser.add_argument("--slippage-bp", type=float, default=1.0)
    parser.add_argument("--exit-cost", type=float, default=0.02,
                        help="Exit cost as fraction of NO bid")
    parser.add_argument("--am-shift-std", type=float, default=0.5,
                        help="Std dev of AM mean shift (°F)")
    parser.add_argument("--output", type=str, default=None,
                        help="Path to save JSON results")
    args = parser.parse_args()

    print("=" * 60)
    print("  ACTIVE MANAGEMENT REPLAY")
    print(f"  Variants: {', '.join(args.variants)}")
    print(f"  Top-k: {args.top_k}")
    print(f"  Bankroll: ${args.bankroll:.2f}")
    print(f"  Slippage: {args.slippage_bp} bp")
    print(f"  Exit cost: {args.exit_cost:.1%}")
    print(f"  AM shift std: {args.am_shift_std:.1f}°F")
    print("=" * 60)
    print()

    results = run_active_management_replay(
        top_k=args.top_k,
        bankroll=args.bankroll,
        slippage_bp=args.slippage_bp,
        exit_cost_fraction=args.exit_cost,
        am_shift_stddev=args.am_shift_std,
        variants=args.variants,
    )

    print_replay_comparison(results)

    # Detailed breakdown per variant
    for name, r in results.items():
        print(f"\n{'─' * 60}")
        print(f"  {name.upper()} — City Breakdown")
        print(f"{'─' * 60}")
        breakdown = r.city_breakdown()
        print(f"  {'City':<15s} {'Trades':>6s} {'MgdPnL':>10s} {'BasePnL':>10s} "
              f"{'Exits':>6s} {'Reduc':>6s}")
        for city, stats in list(breakdown.items())[:10]:
            print(f"  {city:<15s} {stats['trades']:>6d} "
                  f"${stats['managed_pnl']:>9.2f} ${stats['baseline_pnl']:>9.2f} "
                  f"{stats['exits']:>6d} {stats['reduces']:>6d}")

    # Save results
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        all_summaries = {name: r.summary() for name, r in results.items()}
        with open(output_path, "w") as f:
            json.dump(all_summaries, f, indent=2, default=str)
        print(f"\nResults saved to {output_path}")

    # Final go/no-go assessment
    print("\n" + "=" * 60)
    print("  GO / NO-GO ASSESSMENT")
    print("=" * 60)
    if "baseline" in results and "pm_am" in results:
        base = results["baseline"]
        managed = results["pm_am"]
        alpha = managed.total_pnl - base.total_pnl
        sharpe_diff = managed.sharpe() - base.sharpe()
        dd_diff = managed.max_drawdown_pct() - base.max_drawdown_pct()

        print(f"  PM→AM alpha: ${alpha:+.2f}")
        print(f"  Sharpe improvement: {sharpe_diff:+.3f}")
        print(f"  Drawdown change: {dd_diff:+.1f}%")
        print(f"  Exits triggered: {managed.n_exits}")
        print(f"  Loss avoided: ${managed.loss_avoided():.2f}")
        print(f"  Upside sacrificed: ${managed.upside_sacrificed():.2f}")

        if alpha > 0 and sharpe_diff > 0:
            print("\n  VERDICT: PM→AM management appears VALUE-ADDING")
            print("  Recommendation: Enable in SHADOW mode")
        elif alpha > 0:
            print("\n  VERDICT: PnL positive but Sharpe negative")
            print("  Recommendation: More investigation needed")
        else:
            print("\n  VERDICT: PM→AM management appears NEGATIVE")
            print("  Recommendation: Do NOT enable yet")
    print("=" * 60)


if __name__ == "__main__":
    main()
