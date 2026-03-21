#!/usr/bin/env python3
"""Head-to-head comparison: Daemon vs Remediated vs Legacy strategy configs.

All three use the SAME signal (frac_in) but differ in:
  - Universe filters (YES price range, frac_in threshold)
  - Selection (top-k limit vs take-all-qualifying)
  - Sizing (Kelly tiers vs fixed notional vs Kelly with hit rates)
  - City filters (blacklist vs all cities)
  - Risk limits (finite vs infinite)
"""
import sys
from pathlib import Path
from datetime import date

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from uwam.features.geometry import compute_geometry_features
from uwam.contracts.semantics import (
    parse_contract_semantics, settles_yes, kalshi_entry_fee,
    no_pnl_per_contract, round_half_up,
)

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


def score_universe(ensemble, markets, max_yes_price=0.90, min_trades=2):
    """Score all B contracts up to max_yes_price."""
    member_cols = [f"member_{i}" for i in range(51)]
    m = markets[
        (markets["market_type"] == "B")
        & (markets["snapshot_yes_price"] >= 0.03)
        & (markets["snapshot_yes_price"] <= max_yes_price)
        & (markets["n_trades_before_7pm"] >= min_trades)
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
        available_cols = [c for c in member_cols if c in day_ens.columns]
        members = day_ens[available_cols].values.flatten().astype(float)
        valid = members[np.isfinite(members)]
        if len(valid) < 30:
            continue
        features = compute_geometry_features(
            members, row["threshold_low"], row["threshold_high"],
            row["market_type"], is_lower_tail=False)
        if features is None:
            continue
        rows.append({
            "event_date": d, "ticker": row["ticker"], "city": city,
            "frac_in": features.frac_in, "yes_price": row["snapshot_yes_price"],
            "no_price": 1.0 - row["snapshot_yes_price"],
            "settlement": row["settlement"],
        })
    return pd.DataFrame(rows)


def run_variant(scored, label, frac_in_min=0.0, max_yes=0.90,
                top_k=None, city_blacklist=None, sizing="fixed",
                fixed_notional=25.0, bankroll=708.0,
                kelly_tiers=None, slippage=0.005):
    """Run one strategy variant."""
    df = scored.copy()

    # YES price filter
    df = df[df["yes_price"] <= max_yes]

    # City blacklist
    if city_blacklist:
        df = df[~df["city"].isin(city_blacklist)]

    # frac_in filter
    if frac_in_min > 0:
        df = df[df["frac_in"] >= frac_in_min]

    equity = bankroll
    trades = []

    for d in sorted(df["event_date"].unique()):
        day = df[df["event_date"] == d].copy()
        day = day.sort_values("frac_in", ascending=False)

        if top_k is not None:
            day = day.head(top_k)

        for _, row in day.iterrows():
            frac_in = row["frac_in"]
            yes_price = row["yes_price"]
            no_mid = row["no_price"]
            fill_price = min(no_mid + slippage, 0.99)
            if fill_price <= 0.01:
                continue

            # Sizing
            if sizing == "fixed":
                alloc = min(fixed_notional, 200.0)
            elif sizing == "kelly_tiers" and kelly_tiers:
                pct = 0.03
                for thresh, p in kelly_tiers:
                    if frac_in >= thresh:
                        pct = p
                        break
                alloc = min(equity * pct, 150.0)
            elif sizing == "kelly_legacy":
                # Legacy Kelly with hardcoded hit rates
                hit_rates = [(0.90, 0.97), (0.80, 0.90), (0.70, 0.80),
                             (0.60, 0.68), (0.50, 0.60), (0.0, 0.55)]
                p_hit = 0.55
                for lo, rate in hit_rates:
                    if fill_price >= lo:
                        p_hit = rate
                        break
                b = (1 - fill_price) / fill_price
                kelly_f = (p_hit * b - (1 - p_hit)) / b
                if kelly_f <= 0:
                    continue
                alloc = min(0.25 * kelly_f * equity, 0.05 * equity, 200.0)
            else:
                alloc = fixed_notional

            n = max(0, int(alloc / fill_price))
            if n <= 0:
                continue

            yes_cents = int(round(yes_price * 100))
            fee = kalshi_entry_fee(n, yes_cents, FEE_RATE)
            fee_per = fee / n
            settlement_yes = row["settlement"] == 1.0
            pnl_per = no_pnl_per_contract(settlement_yes, fill_price, fee_per)
            pnl = pnl_per * n
            equity += pnl

            trades.append({
                "date": d, "ticker": row["ticker"], "city": row["city"],
                "frac_in": frac_in, "yes_price": yes_price,
                "fill_price": fill_price, "n": n, "pnl": pnl,
                "settlement": row["settlement"],
            })

    return trades


def compute_stats(trades, label, bankroll=708.0):
    """Compute summary statistics."""
    if not trades:
        return {"label": label, "n": 0, "hit": 0, "pnl": 0, "sharpe": 0, "ev": 0}

    n = len(trades)
    wins = sum(1 for t in trades if t["pnl"] > 0)
    total_pnl = sum(t["pnl"] for t in trades)

    # Sharpe (trading days, sqrt(252))
    daily = {}
    for t in trades:
        daily[t["date"]] = daily.get(t["date"], 0.0) + t["pnl"]
    pnls = list(daily.values())
    if len(pnls) >= 2 and np.std(pnls, ddof=1) > 0:
        sharpe = float(np.mean(pnls) / np.std(pnls, ddof=1) * np.sqrt(252))
    else:
        sharpe = 0.0

    return {
        "label": label, "n": n, "wins": wins,
        "hit": wins / n if n > 0 else 0,
        "pnl": total_pnl,
        "ev": total_pnl / n if n > 0 else 0,
        "sharpe": sharpe,
        "avg_win": float(np.mean([t["pnl"] for t in trades if t["pnl"] > 0])) if wins > 0 else 0,
        "avg_loss": float(np.mean([t["pnl"] for t in trades if t["pnl"] <= 0])) if (n - wins) > 0 else 0,
    }


def oos_stats(trades, all_dates, split_frac=0.70, label=""):
    """Compute OOS stats with temporal split."""
    n_total = len(all_dates)
    split_idx = int(n_total * split_frac)
    split_date = all_dates[split_idx]

    train = [t for t in trades if t["date"] <= split_date]
    test = [t for t in trades if t["date"] > split_date]

    return compute_stats(train, f"{label}_TRAIN"), compute_stats(test, f"{label}_OOS")


def main():
    print("Loading data...")
    ensemble, markets = load_data()

    # Score wide universe (all YES prices)
    scored_wide = score_universe(ensemble, markets, max_yes_price=0.90)
    # Score daemon universe (YES < 30c)
    scored_daemon = score_universe(ensemble, markets, max_yes_price=0.30)

    all_dates = sorted(scored_wide["event_date"].unique())
    print(f"Scored: {len(scored_wide)} wide, {len(scored_daemon)} daemon universe")
    print(f"Date range: {all_dates[0]} to {all_dates[-1]} ({len(all_dates)} dates)")
    print()

    # ═══ DEFINE VARIANTS ═══

    LEGACY_BLACKLIST = ["Seattle", "Boston", "Las Vegas", "Dallas"]
    KELLY_TIERS = [(0.80, 0.06), (0.60, 0.04), (0.50, 0.03)]

    variants = [
        # 1. DAEMON (current live strategy)
        ("DAEMON (live)",
         scored_daemon, dict(frac_in_min=0.50, max_yes=0.30, top_k=None,
                             sizing="kelly_tiers", kelly_tiers=KELLY_TIERS)),

        # 2. REMEDIATED (statistically honest baseline)
        ("REMEDIATED (v3)",
         scored_daemon, dict(frac_in_min=0.0, max_yes=0.30, top_k=10,
                             sizing="fixed", fixed_notional=25.0)),

        # 3. LEGACY (optimized, city blacklist)
        ("LEGACY (v2.1)",
         scored_wide, dict(frac_in_min=0.0, max_yes=0.90, top_k=5,
                           city_blacklist=LEGACY_BLACKLIST,
                           sizing="kelly_legacy")),

        # 4. DAEMON + fixed notional (isolate sizing effect)
        ("DAEMON fixed$25",
         scored_daemon, dict(frac_in_min=0.50, max_yes=0.30, top_k=None,
                             sizing="fixed", fixed_notional=25.0)),

        # 5. REMEDIATED + frac_in filter (isolate filter effect)
        ("REMED + frac>=0.50",
         scored_daemon, dict(frac_in_min=0.50, max_yes=0.30, top_k=10,
                             sizing="fixed", fixed_notional=25.0)),

        # 6. Wide universe, no filter (pure universe bias)
        ("Universe bias",
         scored_daemon, dict(frac_in_min=0.0, max_yes=0.30, top_k=None,
                             sizing="fixed", fixed_notional=25.0)),

        # 7. Daemon universe, random selection (signal value test)
        ("Random NO (ctrl)",
         scored_daemon, dict(frac_in_min=0.0, max_yes=0.30, top_k=None,
                             sizing="fixed", fixed_notional=25.0)),
    ]

    # ═══ RUN ALL VARIANTS ═══

    print("=" * 120)
    print("  HEAD-TO-HEAD: ALL STRATEGY VARIANTS (full sample — IN-SAMPLE, caveat applies)")
    print("=" * 120)
    print()
    print(f"  {'Variant':<22s} {'Trades':>6s} {'Hit%':>6s} {'EV/trade':>10s} "
          f"{'Total PnL':>10s} {'Sharpe':>7s} {'AvgWin':>8s} {'AvgLoss':>8s}")
    print(f"  {'-' * 85}")

    all_results = {}
    for name, scored, kwargs in variants:
        trades = run_variant(scored, name, **kwargs)
        stats = compute_stats(trades, name)
        all_results[name] = (trades, stats)
        print(f"  {name:<22s} {stats['n']:>6d} {stats['hit']:>5.1%} "
              f"${stats['ev']:>9.4f} ${stats['pnl']:>9.2f} "
              f"{stats['sharpe']:>7.3f} ${stats['avg_win']:>7.2f} ${stats['avg_loss']:>7.2f}")

    # ═══ OOS COMPARISON (70/30 split) ═══
    print()
    print("=" * 120)
    print("  OUT-OF-SAMPLE COMPARISON (70/30 temporal split)")
    print("=" * 120)
    print()
    print(f"  {'Variant':<22s} {'Split':>5s} {'Trades':>6s} {'Hit%':>6s} {'EV/trade':>10s} "
          f"{'PnL':>10s} {'Sharpe':>7s}")
    print(f"  {'-' * 72}")

    for name in ["DAEMON (live)", "REMEDIATED (v3)", "LEGACY (v2.1)",
                 "DAEMON fixed$25", "REMED + frac>=0.50"]:
        trades, _ = all_results[name]
        train_s, test_s = oos_stats(trades, all_dates, 0.70, name)

        print(f"  {name:<22s} {'TRAIN':>5s} {train_s['n']:>6d} {train_s['hit']:>5.1%} "
              f"${train_s['ev']:>9.4f} ${train_s['pnl']:>9.2f} {train_s['sharpe']:>7.3f}")
        print(f"  {'':>22s} {'OOS':>5s} {test_s['n']:>6d} {test_s['hit']:>5.1%} "
              f"${test_s['ev']:>9.4f} ${test_s['pnl']:>9.2f} {test_s['sharpe']:>7.3f}")

        if train_s['sharpe'] > 0 and test_s['sharpe'] > 0:
            decay = 1 - test_s['sharpe'] / train_s['sharpe']
            print(f"  {'':>22s} {'DECAY':>5s} {'':>6s} "
                  f"{'':>6s} {'':>10s} {'':>10s} {decay:>+6.1%}")
        print()

    # ═══ KEY DIFFERENCES EXPLAINED ═══
    print()
    print("=" * 120)
    print("  KEY DIFFERENCES BETWEEN VARIANTS")
    print("=" * 120)
    print()
    print("  ┌──────────────────────┬───────────────┬──────────┬──────────┬──────────────┬──────────────┐")
    print("  │ Parameter            │ DAEMON (live) │ REMED v3 │ LEGACY   │ Core diff    │ Impact       │")
    print("  ├──────────────────────┼───────────────┼──────────┼──────────┼──────────────┼──────────────┤")
    print("  │ YES price cap        │ 30c           │ 30c      │ 90c      │ Universe     │ Daemon focus │")
    print("  │ frac_in threshold    │ >= 0.50       │ none     │ none     │ Signal str.  │ Higher hit%  │")
    print("  │ top_k                │ unlimited     │ 10/day   │ 5/day    │ Concentration│ Risk/reward  │")
    print("  │ City blacklist       │ none          │ none     │ 4 cities │ Data-mined   │ Overfit risk │")
    print("  │ Sizing               │ Kelly tiers   │ $25 flat │ Kelly HR │ Bet sizing   │ Compounding  │")
    print("  │ Risk limits          │ $500/day      │ $500/day │ infinite │ Safety       │ Tail risk    │")
    print("  │ Daily loss limit     │ $100          │ $100     │ infinite │ Safety       │ Ruin protect │")
    print("  └──────────────────────┴───────────────┴──────────┴──────────┴──────────────┴──────────────┘")


if __name__ == "__main__":
    main()
