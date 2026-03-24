#!/usr/bin/env python3
"""Permutation test: is frac_in score truly adding alpha?

Null hypothesis: frac_in has no cross-sectional ranking value beyond
structural NO premium + random noise.

Test procedure:
  1. For each city-date group, shuffle frac_in scores across contracts
  2. Run the exact same top-k selection and sizing
  3. Repeat N times (default 1000)
  4. Compute the distribution of Sharpe / PnL under the null
  5. Compare observed frac_in Sharpe to the null distribution
  6. Report empirical p-value

If frac_in is doing real work, its Sharpe should be in the extreme
right tail of the null distribution.

Usage (WSL):
    python scripts/run_permutation_tests.py
    python scripts/run_permutation_tests.py --n-perms 2000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from uwam.config.remediated import RemediatedConfig, ReplayAssumptions
from uwam.replay.strict_engine import (
    load_ensemble_data,
    load_settled_markets,
    run_strict_replay,
)


def main():
    parser = argparse.ArgumentParser(description="Permutation Test for frac_in")
    parser.add_argument("--n-perms", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", default="base",
                        choices=["optimistic", "base", "strict", "conservative"])
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    config = RemediatedConfig(top_k=args.top_k)
    assumptions_map = {
        "optimistic": ReplayAssumptions.optimistic(),
        "base": ReplayAssumptions.base(),
        "strict": ReplayAssumptions.strict(),
        "conservative": ReplayAssumptions.conservative(),
    }
    assumptions = assumptions_map[args.mode]

    print("=" * 80)
    print(f"  PERMUTATION TEST — frac_in V3")
    print(f"  Null: frac_in has no cross-sectional ranking value")
    print(f"  Permutations: {args.n_perms} | Mode: {args.mode} | top_k: {args.top_k}")
    print("=" * 80)

    # Load data
    print("\n[1] Loading data...")
    ensemble_data = load_ensemble_data()
    markets = load_settled_markets()

    # Run true frac_in strategy
    print("\n[2] Running true frac_in strategy...")
    result_true = run_strict_replay(
        ensemble_data, markets, config=config, assumptions=assumptions, strategy="frac_in"
    )
    true_sharpe = result_true.metrics.sharpe
    true_pnl = result_true.metrics.total_pnl
    true_hit = result_true.metrics.hit_rate
    print(f"  True Sharpe: {true_sharpe:.4f}")
    print(f"  True PnL: ${true_pnl:.2f}")
    print(f"  True hit rate: {true_hit:.4f}")

    # Run permutations (shuffle scores within city-date, then top-k select)
    print(f"\n[3] Running {args.n_perms} permutations...")
    rng = np.random.RandomState(args.seed)
    null_sharpes = []
    null_pnls = []
    null_hits = []

    t0 = time.time()
    for i in range(args.n_perms):
        # Use random strategy (shuffled score)
        np.random.seed(rng.randint(0, 2**31))
        r = run_strict_replay(
            ensemble_data, markets, config=config, assumptions=assumptions, strategy="random"
        )
        null_sharpes.append(r.metrics.sharpe)
        null_pnls.append(r.metrics.total_pnl)
        null_hits.append(r.metrics.hit_rate)

        if (i + 1) % 100 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta = (args.n_perms - i - 1) / rate
            print(f"  {i+1}/{args.n_perms} done ({rate:.1f}/s, ETA {eta:.0f}s)")

    elapsed = time.time() - t0
    null_sharpes = np.array(null_sharpes)
    null_pnls = np.array(null_pnls)
    null_hits = np.array(null_hits)

    # Compute p-values
    p_sharpe = float(np.mean(null_sharpes >= true_sharpe))
    p_pnl = float(np.mean(null_pnls >= true_pnl))
    p_hit = float(np.mean(null_hits >= true_hit))

    print(f"\n  Completed in {elapsed:.1f}s")

    # Report
    print("\n" + "=" * 80)
    print("  PERMUTATION TEST RESULTS")
    print("=" * 80)
    print(f"  {'Metric':<20s} {'True':>10s} {'Null Mean':>10s} {'Null Std':>10s} "
          f"{'p-value':>10s} {'Significant?':>12s}")
    print(f"  {'-'*72}")

    rows = [
        ("Sharpe", true_sharpe, np.mean(null_sharpes), np.std(null_sharpes), p_sharpe),
        ("PnL", true_pnl, np.mean(null_pnls), np.std(null_pnls), p_pnl),
        ("Hit Rate", true_hit, np.mean(null_hits), np.std(null_hits), p_hit),
    ]

    for name, true_val, null_mean, null_std, pval in rows:
        sig = "YES ***" if pval < 0.01 else ("YES **" if pval < 0.05 else ("YES *" if pval < 0.10 else "NO"))
        print(f"  {name:<20s} {true_val:>10.4f} {null_mean:>10.4f} {null_std:>10.4f} "
              f"{pval:>10.4f} {sig:>12s}")

    print(f"\n  Null distribution percentiles (Sharpe):")
    for p in [5, 25, 50, 75, 95, 99]:
        print(f"    {p}th: {np.percentile(null_sharpes, p):.4f}")
    print(f"    True: {true_sharpe:.4f}")

    # Save
    out_dir = Path(__file__).resolve().parents[1] / "data" / "replay"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {
        "test": "permutation",
        "n_permutations": args.n_perms,
        "replay_mode": args.mode,
        "top_k": args.top_k,
        "true": {
            "sharpe": round(true_sharpe, 4),
            "pnl": round(true_pnl, 2),
            "hit_rate": round(true_hit, 4),
        },
        "null_distribution": {
            "sharpe_mean": round(float(np.mean(null_sharpes)), 4),
            "sharpe_std": round(float(np.std(null_sharpes)), 4),
            "sharpe_p5": round(float(np.percentile(null_sharpes, 5)), 4),
            "sharpe_p50": round(float(np.percentile(null_sharpes, 50)), 4),
            "sharpe_p95": round(float(np.percentile(null_sharpes, 95)), 4),
            "sharpe_p99": round(float(np.percentile(null_sharpes, 99)), 4),
        },
        "p_values": {
            "sharpe": round(p_sharpe, 4),
            "pnl": round(p_pnl, 4),
            "hit_rate": round(p_hit, 4),
        },
        "conclusion": (
            "frac_in adds SIGNIFICANT alpha" if p_sharpe < 0.05
            else "frac_in does NOT significantly outperform random"
        ),
        "elapsed_seconds": round(elapsed, 1),
    }

    out_path = out_dir / "permutation_test_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Saved: {out_path}")


if __name__ == "__main__":
    main()
