#!/usr/bin/env python3
"""Honest walk-forward backtest — NO circular threshold selection.

The core circularity problem: the daemon uses frac_in >= 0.50 as a hard
threshold, but this threshold was chosen AFTER looking at the data. Any
backtest using this threshold is circular.

This script eliminates circularity via walk-forward threshold selection:

  For each month M:
    1. Use all data BEFORE month M as training data
    2. On training data, find the frac_in threshold that maximizes
       risk-adjusted return (Sharpe or EV/trade)
    3. Apply that threshold to month M (out-of-sample)
    4. Record the threshold chosen and the OOS results

The resulting statistics are HONEST: at no point does the strategy use
future information. The threshold is allowed to change over time as
more training data accumulates.

Also implements:
  - Walk-forward city exclusion (exclude cities with negative OOS PnL
    in the training window, re-evaluated each month)
  - Minimum training period (6 months) before trading

Usage:
    python scripts/honest_backtest.py
    python scripts/honest_backtest.py --min-train-months 4
    python scripts/honest_backtest.py --no-city-exclusion
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from uwam.features.geometry import compute_geometry_features
from uwam.contracts.semantics import kalshi_entry_fee, no_pnl_per_contract

ROOT = Path(__file__).resolve().parents[1]
PREDMARKET_DATA = Path("/mnt/c/Users/giaco/projects/predmarket/data/weather")
if not PREDMARKET_DATA.exists():
    PREDMARKET_DATA = Path("C:/Users/giaco/projects/predmarket/data/weather")

CITY_FILE_MAP = {
    "NYC": "NYC_ensemble.parquet", "Denver": "Denver_ensemble.parquet",
    "Chicago": "Chicago_ensemble.parquet", "Austin": "Austin_ensemble.parquet",
    "Washington": "Washington_ensemble.parquet", "Houston": "Houston_ensemble.parquet",
    "San Francisco": "San Francisco_ensemble.parquet",
    "Philadelphia": "Philadelphia_ensemble.parquet",
    "Phoenix": "Phoenix_ensemble.parquet", "Las Vegas": "Las Vegas_ensemble.parquet",
    "Dallas": "Dallas_ensemble.parquet", "Boston": "Boston_ensemble.parquet",
    "Minneapolis": "Minneapolis_ensemble.parquet", "Seattle": "Seattle_ensemble.parquet",
    "Miami": "Miami_ensemble.parquet", "Los Angeles": "Los Angeles_ensemble.parquet",
    "Atlanta": "Atlanta_ensemble.parquet", "Portland": "Portland_ensemble.parquet",
    "Detroit": "Detroit_ensemble.parquet",
}

FEE_RATE = 0.07
SLIPPAGE = 0.005  # base: 0.5c adder
FIXED_NOTIONAL = 25.0
MAX_PER_TRADE = 200.0

# Candidate thresholds to search over
CANDIDATE_THRESHOLDS = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]


def load_data():
    ens_dir = PREDMARKET_DATA / "ensemble_forecasts_real_v3"
    ensemble = {}
    for city, fname in CITY_FILE_MAP.items():
        path = ens_dir / fname
        if path.exists():
            df = pd.read_parquet(path)
            df["date"] = pd.to_datetime(df["date"]).dt.date
            ensemble[city] = df
    mkt_path = PREDMARKET_DATA / "kalshi_markets" / "settled_markets.parquet"
    markets = pd.read_parquet(mkt_path)
    markets["event_date"] = pd.to_datetime(markets["event_date"]).dt.date
    markets["city"] = markets["city"].replace({"Washington DC": "Washington"})
    return ensemble, markets


def score_all(ensemble, markets):
    """Score all B contracts in YES < 30c universe."""
    member_cols = [f"member_{i}" for i in range(51)]
    m = markets[
        (markets["market_type"] == "B")
        & (markets["snapshot_yes_price"] >= 0.03)
        & (markets["snapshot_yes_price"] <= 0.30)
        & (markets["n_trades_before_7pm"] >= 2)
    ].copy()

    rows = []
    for _, row in m.iterrows():
        city = row["city"]
        d = row["event_date"]
        if city not in ensemble:
            continue
        edf = ensemble[city]
        day_ens = edf[edf["date"] == d]
        if day_ens.empty:
            continue
        available = [c for c in member_cols if c in day_ens.columns]
        members = day_ens[available].values.flatten().astype(float)
        valid = members[np.isfinite(members)]
        if len(valid) < 30:
            continue
        feat = compute_geometry_features(
            members, row["threshold_low"], row["threshold_high"],
            row["market_type"], is_lower_tail=False)
        if feat is None:
            continue
        rows.append({
            "event_date": d, "ticker": row["ticker"], "city": city,
            "frac_in": feat.frac_in,
            "yes_price": row["snapshot_yes_price"],
            "no_price": 1.0 - row["snapshot_yes_price"],
            "settlement": row["settlement"],
        })
    return pd.DataFrame(rows)


def simulate_trades(df, threshold, city_exclude=None, slippage=SLIPPAGE):
    """Simulate trades for a given threshold and city exclusion set."""
    if city_exclude:
        df = df[~df["city"].isin(city_exclude)]
    df = df[df["frac_in"] >= threshold]

    trades = []
    for _, row in df.iterrows():
        fill_price = min(row["no_price"] + slippage, 0.99)
        if fill_price <= 0.01:
            continue
        n = max(0, int(min(FIXED_NOTIONAL, MAX_PER_TRADE) / fill_price))
        if n <= 0:
            continue
        yes_cents = int(round(row["yes_price"] * 100))
        fee = kalshi_entry_fee(n, yes_cents, FEE_RATE)
        fee_per = fee / n
        settlement_yes = row["settlement"] == 1.0
        pnl = no_pnl_per_contract(settlement_yes, fill_price, fee_per) * n
        trades.append({
            "date": row["event_date"], "ticker": row["ticker"],
            "city": row["city"], "frac_in": row["frac_in"],
            "yes_price": row["yes_price"], "pnl": pnl,
            "settlement": row["settlement"],
        })
    return trades


def compute_sharpe(trades, bankroll=708.0):
    """Trading-day Sharpe (sqrt(252)) from list of trade dicts."""
    if not trades:
        return 0.0
    daily = {}
    for t in trades:
        daily[t["date"]] = daily.get(t["date"], 0.0) + t["pnl"]
    pnls = list(daily.values())
    if len(pnls) < 2 or np.std(pnls, ddof=1) == 0:
        return 0.0
    return float(np.mean(pnls) / np.std(pnls, ddof=1) * np.sqrt(252))


def select_threshold_on_training(scored_train, metric="sharpe"):
    """Find optimal frac_in threshold on training data.

    Tries each candidate threshold and returns the one that maximizes
    the chosen metric (sharpe or ev_per_trade).
    """
    best_threshold = 0.50  # default
    best_score = -np.inf

    for threshold in CANDIDATE_THRESHOLDS:
        trades = simulate_trades(scored_train, threshold)
        if len(trades) < 20:  # need meaningful sample
            continue
        if metric == "sharpe":
            score = compute_sharpe(trades)
        else:  # ev
            score = sum(t["pnl"] for t in trades) / len(trades) if trades else 0.0

        if score > best_score:
            best_score = score
            best_threshold = threshold

    return best_threshold, best_score


def select_city_exclusions(scored_train, threshold, min_trades=10):
    """Walk-forward city exclusion: exclude cities with negative PnL on training data."""
    trades = simulate_trades(scored_train, threshold)
    city_pnl = defaultdict(lambda: {"pnl": 0.0, "n": 0})
    for t in trades:
        city_pnl[t["city"]]["pnl"] += t["pnl"]
        city_pnl[t["city"]]["n"] += 1

    exclude = set()
    for city, stats in city_pnl.items():
        if stats["n"] >= min_trades and stats["pnl"] < 0:
            exclude.add(city)
    return exclude


def get_month_boundaries(dates):
    """Return list of (year, month) tuples for all months in the data."""
    months = set()
    for d in dates:
        months.add((d.year, d.month))
    return sorted(months)


def main():
    parser = argparse.ArgumentParser(
        description="Honest walk-forward backtest — no circular threshold")
    parser.add_argument("--min-train-months", type=int, default=6,
                        help="Minimum months of data before first trade")
    parser.add_argument("--no-city-exclusion", action="store_true",
                        help="Disable walk-forward city exclusion")
    parser.add_argument("--metric", choices=["sharpe", "ev"], default="sharpe",
                        help="Metric to optimize threshold on (default: sharpe)")
    parser.add_argument("--bankroll", type=float, default=708.0)
    args = parser.parse_args()

    print("=" * 100)
    print("  HONEST WALK-FORWARD BACKTEST")
    print("  No circular threshold selection. Threshold re-optimized each month on PAST data only.")
    print(f"  Min training: {args.min_train_months} months | Metric: {args.metric}")
    print(f"  City exclusion: {'walk-forward' if not args.no_city_exclusion else 'DISABLED'}")
    print(f"  Sizing: fixed ${FIXED_NOTIONAL:.0f} | Slippage: {SLIPPAGE*100:.1f}c")
    print("=" * 100)

    # Load and score
    print("\n[1] Loading data...")
    ensemble, markets = load_data()
    print(f"    {len(ensemble)} cities, {len(markets)} markets")

    print("\n[2] Scoring all B contracts (YES < 30c)...")
    scored = score_all(ensemble, markets)
    print(f"    {len(scored)} scored across {scored['event_date'].nunique()} dates")

    all_dates = sorted(scored["event_date"].unique())
    months = get_month_boundaries(all_dates)
    print(f"    {len(months)} months: {months[0]} to {months[-1]}")

    # ═══ WALK-FORWARD ═══
    print(f"\n[3] Walk-forward ({len(months)} months)...")
    print()

    oos_trades_all = []
    month_results = []

    header = (f"  {'Month':>8s} {'Thresh':>6s} {'Excl':>5s} {'OOS_N':>5s} {'Hit%':>5s} "
              f"{'EV/trade':>9s} {'PnL':>8s} {'Sharpe':>7s} {'Train_N':>7s} "
              f"{'Train_Sharpe':>12s}")
    print(header)
    print(f"  {'-' * 85}")

    for i, (year, month) in enumerate(months):
        # Skip first min_train_months
        if i < args.min_train_months:
            continue

        # Training: all data BEFORE this month
        month_start = date(year, month, 1)
        if month == 12:
            month_end = date(year + 1, 1, 1) - timedelta(days=1)
        else:
            month_end = date(year, month + 1, 1) - timedelta(days=1)

        train = scored[scored["event_date"] < month_start]
        test = scored[
            (scored["event_date"] >= month_start) &
            (scored["event_date"] <= month_end)
        ]

        if len(train) < 100 or len(test) == 0:
            continue

        # Step 1: Select threshold on training data
        best_thresh, train_score = select_threshold_on_training(train, args.metric)

        # Step 2: Select city exclusions on training data (optional)
        if not args.no_city_exclusion:
            city_exclude = select_city_exclusions(train, best_thresh)
        else:
            city_exclude = set()

        # Step 3: Apply to OOS month
        oos_trades = simulate_trades(test, best_thresh, city_exclude)

        # Step 4: Compute OOS stats
        n_oos = len(oos_trades)
        wins = sum(1 for t in oos_trades if t["pnl"] > 0)
        hit = wins / n_oos if n_oos > 0 else 0
        pnl = sum(t["pnl"] for t in oos_trades)
        ev = pnl / n_oos if n_oos > 0 else 0
        sharpe = compute_sharpe(oos_trades)

        # Training stats for context
        train_trades = simulate_trades(train, best_thresh, city_exclude)
        train_sharpe = compute_sharpe(train_trades)

        oos_trades_all.extend(oos_trades)

        month_label = f"{year}-{month:02d}"
        excl_str = f"{len(city_exclude)}" if city_exclude else "0"

        month_results.append({
            "month": month_label,
            "threshold": best_thresh,
            "n_excluded": len(city_exclude),
            "excluded_cities": sorted(city_exclude),
            "oos_n": n_oos,
            "oos_hit": hit,
            "oos_ev": ev,
            "oos_pnl": pnl,
            "oos_sharpe": sharpe,
            "train_n": len(train_trades),
            "train_sharpe": train_sharpe,
        })

        print(f"  {month_label:>8s} {best_thresh:>6.2f} {excl_str:>5s} "
              f"{n_oos:>5d} {hit:>4.1%} "
              f"${ev:>8.4f} ${pnl:>7.2f} {sharpe:>7.3f} "
              f"{len(train_trades):>7d} {train_sharpe:>12.3f}")

    # ═══ AGGREGATE OOS RESULTS ═══
    print()
    print("=" * 100)
    print("  AGGREGATE HONEST OOS RESULTS (all walk-forward months combined)")
    print("=" * 100)

    if oos_trades_all:
        total_n = len(oos_trades_all)
        total_wins = sum(1 for t in oos_trades_all if t["pnl"] > 0)
        total_pnl = sum(t["pnl"] for t in oos_trades_all)
        total_ev = total_pnl / total_n
        total_sharpe = compute_sharpe(oos_trades_all)
        total_hit = total_wins / total_n

        print(f"  Trades:     {total_n}")
        print(f"  Hit rate:   {total_hit:.1%}")
        print(f"  EV/trade:   ${total_ev:.4f}")
        print(f"  Total PnL:  ${total_pnl:.2f}")
        print(f"  Sharpe:     {total_sharpe:.3f}")
        print()

        # Threshold distribution
        thresholds_used = [m["threshold"] for m in month_results]
        print(f"  Threshold choices over time:")
        for thresh in sorted(set(thresholds_used)):
            count = thresholds_used.count(thresh)
            pct = count / len(thresholds_used) * 100
            print(f"    {thresh:.2f}: {count} months ({pct:.0f}%)")

        # City exclusion summary
        if not args.no_city_exclusion:
            all_excluded = defaultdict(int)
            for m in month_results:
                for c in m["excluded_cities"]:
                    all_excluded[c] += 1
            if all_excluded:
                print(f"\n  Walk-forward city exclusions:")
                for city, count in sorted(all_excluded.items(),
                                          key=lambda x: x[1], reverse=True):
                    print(f"    {city}: excluded {count}/{len(month_results)} months "
                          f"({count/len(month_results)*100:.0f}%)")

        # Monthly positive/negative
        pos_months = sum(1 for m in month_results if m["oos_pnl"] > 0)
        neg_months = sum(1 for m in month_results if m["oos_pnl"] <= 0)
        print(f"\n  Positive months: {pos_months}/{len(month_results)}")
        print(f"  Negative months: {neg_months}/{len(month_results)}")

        # City breakdown
        city_pnl = defaultdict(lambda: {"pnl": 0.0, "n": 0, "wins": 0})
        for t in oos_trades_all:
            city_pnl[t["city"]]["pnl"] += t["pnl"]
            city_pnl[t["city"]]["n"] += 1
            if t["pnl"] > 0:
                city_pnl[t["city"]]["wins"] += 1

        print(f"\n  City breakdown (OOS only):")
        print(f"  {'City':<16s} {'N':>5s} {'Hit%':>6s} {'PnL':>10s}")
        print(f"  {'-' * 40}")
        for city, stats in sorted(city_pnl.items(),
                                   key=lambda x: x[1]["pnl"], reverse=True):
            hit_c = stats["wins"] / stats["n"] if stats["n"] > 0 else 0
            print(f"  {city:<16s} {stats['n']:>5d} {hit_c:>5.1%} ${stats['pnl']:>9.2f}")

    else:
        print("  No OOS trades generated.")

    # ═══ COMPARISON WITH FIXED 0.50 THRESHOLD ═══
    print()
    print("=" * 100)
    print("  COMPARISON: HONEST WALK-FORWARD vs FIXED 0.50 (in-sample)")
    print("=" * 100)

    # Fixed 0.50, all cities (the current daemon)
    fixed_trades = simulate_trades(scored, 0.50)
    fixed_n = len(fixed_trades)
    fixed_pnl = sum(t["pnl"] for t in fixed_trades)
    fixed_ev = fixed_pnl / fixed_n if fixed_n > 0 else 0
    fixed_sharpe = compute_sharpe(fixed_trades)
    fixed_hit = sum(1 for t in fixed_trades if t["pnl"] > 0) / fixed_n if fixed_n > 0 else 0

    print(f"\n  {'Method':<28s} {'N':>6s} {'Hit%':>6s} {'EV/trade':>10s} "
          f"{'PnL':>10s} {'Sharpe':>7s} {'Honest?':>7s}")
    print(f"  {'-' * 78}")
    print(f"  {'Fixed 0.50 (in-sample)':<28s} {fixed_n:>6d} {fixed_hit:>5.1%} "
          f"${fixed_ev:>9.4f} ${fixed_pnl:>9.2f} {fixed_sharpe:>7.3f} {'NO':>7s}")
    if oos_trades_all:
        print(f"  {'Walk-forward (honest)':<28s} {total_n:>6d} {total_hit:>5.1%} "
              f"${total_ev:>9.4f} ${total_pnl:>9.2f} {total_sharpe:>7.3f} {'YES':>7s}")

        # How much of the edge survives?
        if fixed_sharpe > 0:
            survival = total_sharpe / fixed_sharpe * 100
            print(f"\n  Edge survival: {survival:.0f}% of in-sample Sharpe retained after honest evaluation")
        if fixed_ev > 0:
            ev_survival = total_ev / fixed_ev * 100
            print(f"  EV survival:   {ev_survival:.0f}% of in-sample EV retained")

    print()
    print("  INTERPRETATION:")
    print("  - 'Fixed 0.50' uses a threshold chosen after seeing ALL the data (circular)")
    print("  - 'Walk-forward' chooses the threshold each month using ONLY past data (honest)")
    print("  - If walk-forward Sharpe is close to fixed, the threshold is genuinely robust")
    print("  - If walk-forward Sharpe is much lower, the 0.50 threshold is overfit")
    print("=" * 100)

    # Save results
    out_dir = ROOT / "data" / "honest_backtest"
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "method": "walk_forward_threshold",
        "min_train_months": args.min_train_months,
        "metric": args.metric,
        "city_exclusion": not args.no_city_exclusion,
        "n_months": len(month_results),
        "months": month_results,
        "aggregate": {
            "n_trades": total_n if oos_trades_all else 0,
            "hit_rate": total_hit if oos_trades_all else 0,
            "ev_per_trade": total_ev if oos_trades_all else 0,
            "total_pnl": total_pnl if oos_trades_all else 0,
            "sharpe": total_sharpe if oos_trades_all else 0,
        },
        "fixed_050_comparison": {
            "n_trades": fixed_n,
            "hit_rate": fixed_hit,
            "ev_per_trade": fixed_ev,
            "total_pnl": fixed_pnl,
            "sharpe": fixed_sharpe,
        },
    }
    out_path = out_dir / "honest_backtest_results.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"\n  Results saved to {out_path}")


if __name__ == "__main__":
    main()
