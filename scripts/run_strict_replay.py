#!/usr/bin/env python3
"""Run strict replay with honest assumptions.

This is the canonical replay script for the remediated strategy.
It replaces run_replay.py with:
  - NWS-aligned frac_in (2°F window)
  - Canonical metrics (all calendar days, pct returns, ddof=1, sqrt(365))
  - No city blacklist
  - Fixed notional sizing (not Kelly with full-sample hit rates)
  - Multiple replay modes (optimistic/base/strict/conservative)
  - Settlement verification via contract semantics engine
  - Random NO baseline for comparison

Usage (WSL):
    python scripts/run_strict_replay.py
    python scripts/run_strict_replay.py --mode strict
    python scripts/run_strict_replay.py --mode conservative --top-k 5
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from uwam.config.remediated import RemediatedConfig, ReplayAssumptions, ReplayMode
from uwam.replay.strict_engine import (
    load_ensemble_data,
    load_settled_markets,
    run_strict_replay,
)


def main():
    parser = argparse.ArgumentParser(description="Strict Replay — Remediated Strategy")
    parser.add_argument("--mode", choices=["optimistic", "base", "strict", "conservative"],
                        default="base", help="Replay execution assumptions")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--notional", type=float, default=25.0)
    parser.add_argument("--bankroll", type=float, default=1000.0)
    parser.add_argument("--seed", type=int, default=42, help="Random seed for baseline")
    args = parser.parse_args()

    # Build config
    config = RemediatedConfig(
        top_k=args.top_k,
        fixed_notional=args.notional,
        bankroll=args.bankroll,
    )

    # Build assumptions
    assumptions_map = {
        "optimistic": ReplayAssumptions.optimistic(),
        "base": ReplayAssumptions.base(),
        "strict": ReplayAssumptions.strict(),
        "conservative": ReplayAssumptions.conservative(),
    }
    assumptions = assumptions_map[args.mode]

    print("=" * 80)
    print(f"  STRICT REPLAY — Remediated frac_in V3")
    print(f"  Mode: {args.mode} | top_k: {args.top_k} | notional: ${args.notional}")
    print(f"  Bankroll: ${args.bankroll} | City blacklist: NONE")
    print(f"  Fill: {assumptions.fill_price_rule} | Slippage: {assumptions.slippage_cents}c")
    print(f"  NWS-aligned frac_in: YES | Canonical metrics: YES")
    print("=" * 80)

    # Load data
    print("\n[1] Loading data...")
    ensemble_data = load_ensemble_data()
    markets = load_settled_markets()
    print(f"  {len(ensemble_data)} cities, {len(markets)} settled markets")

    # Run frac_in strategy
    print(f"\n[2] Running frac_in V3 ({args.mode})...")
    result_frac = run_strict_replay(
        ensemble_data, markets, config=config, assumptions=assumptions, strategy="frac_in"
    )
    m = result_frac.metrics
    print(f"\n  frac_in V3 Results:")
    print(f"  {m.label()}")
    print(f"  Settlement mismatches: {result_frac.settlement_mismatches}")

    # Run random NO baseline
    print(f"\n[3] Running random NO baseline ({args.mode})...")
    np.random.seed(args.seed)
    result_random = run_strict_replay(
        ensemble_data, markets, config=config, assumptions=assumptions, strategy="random"
    )
    mr = result_random.metrics
    print(f"\n  Random NO Results:")
    print(f"  {mr.label()}")

    # Comparison
    print("\n" + "=" * 80)
    print("  COMPARISON (canonical metrics)")
    print("=" * 80)
    print(f"  {'Metric':<30s} {'frac_in':>12s} {'Random NO':>12s} {'Delta':>12s}")
    print(f"  {'-'*66}")

    comparisons = [
        ("Sharpe (canonical)", m.sharpe, mr.sharpe),
        ("Sharpe (trading-days)", m.sharpe_trading_days_only, mr.sharpe_trading_days_only),
        ("Total PnL", m.total_pnl, mr.total_pnl),
        ("Hit Rate", m.hit_rate, mr.hit_rate),
        ("Profit Factor", m.profit_factor, mr.profit_factor),
        ("EV/trade", m.ev_per_trade, mr.ev_per_trade),
        ("Max DD%", m.max_drawdown_pct, mr.max_drawdown_pct),
        ("Trades", float(m.n_trades), float(mr.n_trades)),
    ]

    for name, v1, v2 in comparisons:
        delta = v1 - v2
        print(f"  {name:<30s} {v1:>12.4f} {v2:>12.4f} {delta:>+12.4f}")

    # City breakdown
    print(f"\n  City breakdown (frac_in V3):")
    for city, data in result_frac.city_breakdown().items():
        print(f"    {city:<20s} {data['trades']:>5d} trades  "
              f"${data['pnl']:>8.2f}  {data['hit_rate']:.1%}")

    # Price bucket breakdown
    print(f"\n  Price bucket breakdown (frac_in V3):")
    for bucket, data in result_frac.bucket_breakdown().items():
        print(f"    {bucket:<10s} {data['trades']:>5d} trades  "
              f"${data['pnl']:>8.2f}  {data['hit_rate']:.1%}")

    # Save results
    out_dir = Path(__file__).resolve().parents[1] / "data" / "replay"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "strategy": "frac_in_v3_remediated",
        "replay_mode": args.mode,
        "config": {
            "top_k": args.top_k,
            "notional": args.notional,
            "bankroll": args.bankroll,
            "city_blacklist": [],
            "nws_aligned_frac_in": True,
            "sizing_mode": "fixed_notional",
        },
        "frac_in": {
            "n_trades": m.n_trades,
            "sharpe_canonical": round(m.sharpe, 4),
            "sharpe_trading_days_only": round(m.sharpe_trading_days_only, 4),
            "total_pnl": round(m.total_pnl, 2),
            "hit_rate": round(m.hit_rate, 4),
            "profit_factor": round(m.profit_factor, 4),
            "max_drawdown_pct": round(m.max_drawdown_pct, 2),
            "ev_per_trade": round(m.ev_per_trade, 6),
            "settlement_mismatches": result_frac.settlement_mismatches,
        },
        "random_no": {
            "n_trades": mr.n_trades,
            "sharpe_canonical": round(mr.sharpe, 4),
            "sharpe_trading_days_only": round(mr.sharpe_trading_days_only, 4),
            "total_pnl": round(mr.total_pnl, 2),
            "hit_rate": round(mr.hit_rate, 4),
        },
        "incremental": {
            "sharpe_delta": round(m.sharpe - mr.sharpe, 4),
            "pnl_delta": round(m.total_pnl - mr.total_pnl, 2),
            "hit_rate_delta": round(m.hit_rate - mr.hit_rate, 4),
        },
    }

    out_path = out_dir / f"strict_replay_{args.mode}.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Saved: {out_path}")


if __name__ == "__main__":
    main()
