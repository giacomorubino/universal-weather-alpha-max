#!/usr/bin/env python3
"""Daemon strategy backtest -- honest OOS and walk-forward analysis.

Tests the daemon's EXACT filter against historical data:
  - frac_in >= 0.50 AND YES < 30c
  - B-only, NO-only, all cities
  - Kelly-by-tier sizing (3/4/6% equity at 0.50/0.60/0.80 frac_in)

INTEGRITY CAVEATS (you MUST read these before trusting any number):
  1. IN-SAMPLE FILTER: The thresholds (0.50, 30c) were chosen AFTER looking
     at this data. Full-sample results are circular. Only the OOS holdout
     and walk-forward folds provide meaningful signal estimates.
  2. PRICE TIMING: snapshot_yes_price was captured BEFORE the 12z ECMWF
     ensemble arrives (~5:50 PM ET). The daemon trades AFTER arrival,
     when prices may have partially adjusted. This overstates the edge
     available at execution time. See strict_engine.py:load_settled_markets()
     for full timing documentation.
  3. KELLY SIZES: The tier percentages (3/4/6%) are derived from the same
     historical hit rates. Quarter-Kelly dampens but doesn't eliminate this.
  4. NO MARKET IMPACT: The daemon's orders would move prices. Unmodeled.
  5. FILL PRICE PROXY: The 0.5c spread adder (slippage_adder=0.005) is
     a proxy for crossing the NO ask. Actual spreads may be wider,
     especially for low-YES-price contracts. Run scripts/validate_spreads.py
     to compare against live orderbook data.

Analysis structure:
  A. Full-sample statistics (labeled IN-SAMPLE)
  B. Temporal OOS splits (50/50, 60/40, 70/30) -- train stats vs holdout
  C. Walk-forward (5 expanding folds) -- temporal stability
  D. Random NO baseline in same universe -- isolates signal value
  E. Execution sensitivity (4 slippage modes)

Usage:
    python scripts/daemon_backtest.py
    python scripts/daemon_backtest.py --bankroll 708
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from uwam.features.geometry import compute_geometry_features
from uwam.contracts.semantics import (
    parse_contract_semantics, settles_yes, kalshi_entry_fee,
    no_pnl_per_contract, round_half_up,
)

ROOT = Path(__file__).resolve().parents[1]

# ── Data paths (Windows + WSL) ──
PREDMARKET_DATA = Path("/mnt/c/Users/giaco/projects/predmarket/data/weather")
if not PREDMARKET_DATA.exists():
    PREDMARKET_DATA = Path("C:/Users/giaco/projects/predmarket/data/weather")

CITY_FILE_MAP = {
    "NYC": "NYC_ensemble.parquet",
    "Denver": "Denver_ensemble.parquet",
    "Chicago": "Chicago_ensemble.parquet",
    "Austin": "Austin_ensemble.parquet",
    "Washington": "Washington_ensemble.parquet",
    "Houston": "Houston_ensemble.parquet",
    "San Francisco": "San Francisco_ensemble.parquet",
    "Philadelphia": "Philadelphia_ensemble.parquet",
    "Phoenix": "Phoenix_ensemble.parquet",
    "Las Vegas": "Las Vegas_ensemble.parquet",
    "Dallas": "Dallas_ensemble.parquet",
    "Boston": "Boston_ensemble.parquet",
    "Minneapolis": "Minneapolis_ensemble.parquet",
    "Seattle": "Seattle_ensemble.parquet",
    "Miami": "Miami_ensemble.parquet",
    "Los Angeles": "Los Angeles_ensemble.parquet",
    "Atlanta": "Atlanta_ensemble.parquet",
    "Portland": "Portland_ensemble.parquet",
    "Detroit": "Detroit_ensemble.parquet",
}

# ── Daemon filter constants ──
MIN_FRAC_IN = 0.50
MAX_YES_PRICE = 0.30      # YES < 30c
FEE_RATE = 0.07
MIN_VALID_MEMBERS = 30
MIN_TRADES_LIQUIDITY = 2   # n_trades_before_7pm >= 2

# ── Kelly-by-tier sizing ──
KELLY_TIERS = [(0.80, 0.06), (0.60, 0.04), (0.50, 0.03)]
MAX_PER_TRADE = 150.0

# ── Slippage modes ──
SLIPPAGE_MODES = {
    "optimistic": 0.000,   # midpoint fill
    "base":       0.005,   # ask-side (+0.5c)
    "strict":     0.015,   # ask + 1c slippage
    "conservative": 0.025, # ask + 2c slippage
}


# ═══════════════════════════════════════════════
#  Data structures
# ═══════════════════════════════════════════════

@dataclass
class DaemonTrade:
    """One hypothetical daemon trade."""
    event_date: date
    ticker: str
    city: str
    frac_in: float
    yes_price: float
    no_price: float
    fill_price: float
    settlement: float       # 0.0 = NO wins, 1.0 = YES wins
    settlement_verified: bool
    n_contracts: int
    fee: float
    pnl: float
    kelly_tier: str         # "aggressive", "standard", "conservative"


@dataclass
class BacktestResult:
    """Result for one backtest run."""
    label: str
    trades: list[DaemonTrade] = field(default_factory=list)
    settlement_mismatches: int = 0

    @property
    def n_trades(self) -> int:
        return len(self.trades)

    @property
    def n_wins(self) -> int:
        return sum(1 for t in self.trades if t.pnl > 0)

    @property
    def hit_rate(self) -> float:
        return self.n_wins / self.n_trades if self.n_trades > 0 else 0.0

    @property
    def total_pnl(self) -> float:
        return sum(t.pnl for t in self.trades)

    @property
    def ev_per_trade(self) -> float:
        return self.total_pnl / self.n_trades if self.n_trades > 0 else 0.0

    @property
    def avg_win(self) -> float:
        wins = [t.pnl for t in self.trades if t.pnl > 0]
        return float(np.mean(wins)) if wins else 0.0

    @property
    def avg_loss(self) -> float:
        losses = [t.pnl for t in self.trades if t.pnl <= 0]
        return float(np.mean(losses)) if losses else 0.0

    @property
    def profit_factor(self) -> float:
        gp = sum(t.pnl for t in self.trades if t.pnl > 0)
        gl = sum(abs(t.pnl) for t in self.trades if t.pnl <= 0)
        return gp / gl if gl > 0 else float("inf") if gp > 0 else 0.0

    def sharpe_trading_days(self) -> float:
        """Dollar Sharpe (trading days only, sqrt(252))."""
        if not self.trades:
            return 0.0
        daily: dict[date, float] = {}
        for t in self.trades:
            daily[t.event_date] = daily.get(t.event_date, 0.0) + t.pnl
        pnls = list(daily.values())
        if len(pnls) < 2 or np.std(pnls, ddof=1) == 0:
            return 0.0
        return float(np.mean(pnls) / np.std(pnls, ddof=1) * np.sqrt(252))

    def city_breakdown(self) -> dict[str, dict]:
        cities: dict[str, dict] = {}
        for t in self.trades:
            if t.city not in cities:
                cities[t.city] = {"n": 0, "wins": 0, "pnl": 0.0}
            cities[t.city]["n"] += 1
            cities[t.city]["pnl"] += t.pnl
            if t.pnl > 0:
                cities[t.city]["wins"] += 1
        for c in cities.values():
            c["hit"] = c["wins"] / c["n"] if c["n"] > 0 else 0
        return dict(sorted(cities.items(), key=lambda x: x[1]["pnl"], reverse=True))

    def tier_breakdown(self) -> dict[str, dict]:
        tiers: dict[str, dict] = {}
        for t in self.trades:
            tier = t.kelly_tier
            if tier not in tiers:
                tiers[tier] = {"n": 0, "wins": 0, "pnl": 0.0}
            tiers[tier]["n"] += 1
            tiers[tier]["pnl"] += t.pnl
            if t.pnl > 0:
                tiers[tier]["wins"] += 1
        for c in tiers.values():
            c["hit"] = c["wins"] / c["n"] if c["n"] > 0 else 0
        return tiers

    def frac_in_histogram(self) -> dict[str, dict]:
        """Break down by frac_in bucket."""
        buckets: dict[str, dict] = {}
        for t in self.trades:
            if t.frac_in >= 0.80:
                b = "0.80+"
            elif t.frac_in >= 0.60:
                b = "0.60-0.80"
            else:
                b = "0.50-0.60"
            if b not in buckets:
                buckets[b] = {"n": 0, "wins": 0, "pnl": 0.0}
            buckets[b]["n"] += 1
            buckets[b]["pnl"] += t.pnl
            if t.pnl > 0:
                buckets[b]["wins"] += 1
        for c in buckets.values():
            c["hit"] = c["wins"] / c["n"] if c["n"] > 0 else 0
        return buckets


# ═══════════════════════════════════════════════
#  Core replay logic
# ═══════════════════════════════════════════════

def _kelly_tier(frac_in: float) -> tuple[float, str]:
    """Return (max_pct, tier_name) for given frac_in."""
    for threshold, pct in KELLY_TIERS:
        if frac_in >= threshold:
            name = {0.06: "aggressive", 0.04: "standard", 0.03: "conservative"}[pct]
            return pct, name
    return 0.03, "conservative"


def _daemon_size(frac_in: float, no_price: float, bankroll: float) -> int:
    """Daemon's Kelly-by-tier sizing."""
    if no_price <= 0.01 or no_price >= 0.99:
        return 0
    pct, _ = _kelly_tier(frac_in)
    alloc = min(bankroll * pct, MAX_PER_TRADE)
    return max(0, int(alloc / no_price))


def load_data() -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Load ensemble forecasts and settled markets."""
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


def score_all_dates(
    ensemble: dict[str, pd.DataFrame],
    markets: pd.DataFrame,
) -> pd.DataFrame:
    """Score every B-contract with YES < 30c, computing frac_in.

    Returns a DataFrame with one row per scored contract:
      event_date, ticker, city, frac_in, yes_price, no_price,
      settlement, settlement_verified, obs_high, threshold_low, threshold_high
    """
    member_cols = [f"member_{i}" for i in range(51)]

    # Pre-filter markets: B-only, YES < 30c, quoted
    m = markets[
        (markets["market_type"] == "B")
        & (markets["snapshot_yes_price"] >= 0.03)
        & (markets["snapshot_yes_price"] <= MAX_YES_PRICE)
        & (markets["n_trades_before_7pm"] >= MIN_TRADES_LIQUIDITY)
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
        if len(valid) < MIN_VALID_MEMBERS:
            continue

        features = compute_geometry_features(
            members, row["threshold_low"], row["threshold_high"],
            row["market_type"], is_lower_tail=False,
        )
        if features is None:
            continue

        # Verify settlement independently
        settlement_verified = False
        if pd.notna(row.get("obs_high")):
            obs_int = round_half_up(row["obs_high"])
            sem = parse_contract_semantics(row["ticker"], is_lower_tail=None)
            if sem is not None:
                expected = 1.0 if settles_yes(sem, obs_int) else 0.0
                settlement_verified = abs(expected - row["settlement"]) < 0.01

        rows.append({
            "event_date": d,
            "ticker": row["ticker"],
            "city": city,
            "frac_in": features.frac_in,
            "yes_price": row["snapshot_yes_price"],
            "no_price": 1.0 - row["snapshot_yes_price"],
            "settlement": row["settlement"],
            "settlement_verified": settlement_verified,
            "obs_high": row.get("obs_high"),
            "threshold_low": row["threshold_low"],
            "threshold_high": row["threshold_high"],
        })

    return pd.DataFrame(rows)


def run_daemon_replay(
    scored: pd.DataFrame,
    bankroll: float = 708.0,
    slippage_adder: float = 0.005,  # added to no_mid to get fill price
    use_kelly: bool = True,
    fixed_notional: float = 25.0,
    label: str = "",
    use_random: bool = False,
) -> BacktestResult:
    """Replay the daemon's filter + sizing on pre-scored data.

    Args:
        scored: DataFrame from score_all_dates().
        bankroll: Starting equity.
        slippage_adder: Added to (1 - yes_price) to get fill price.
        use_kelly: If True, use Kelly-by-tier. If False, use fixed_notional.
        fixed_notional: Used when use_kelly=False.
        label: Human label for this run.
        use_random: If True, ignore frac_in filter and randomly select
                    the same number of trades per day (for baseline).
    """
    result = BacktestResult(label=label)
    equity = bankroll

    if use_random:
        # For random baseline: pick trades from the SAME universe (YES < 30c, B-only)
        # but ignore frac_in. Take ALL contracts in universe on each day.
        qualifying = scored.copy()
    else:
        # Daemon filter: frac_in >= 0.50
        qualifying = scored[scored["frac_in"] >= MIN_FRAC_IN].copy()

    for d in sorted(qualifying["event_date"].unique()):
        day = qualifying[qualifying["event_date"] == d]

        if use_random:
            # Randomly sample same count as daemon would pick
            daemon_count = len(scored[
                (scored["event_date"] == d) & (scored["frac_in"] >= MIN_FRAC_IN)
            ])
            if daemon_count == 0:
                continue
            if len(day) > daemon_count:
                day = day.sample(n=daemon_count, random_state=42 + hash(str(d)) % 10000)

        for _, row in day.iterrows():
            frac_in = row["frac_in"]
            yes_price = row["yes_price"]
            no_mid = row["no_price"]

            # Fill price with slippage
            fill_price = min(no_mid + slippage_adder, 0.99)
            if fill_price <= 0.01:
                continue

            # Size
            if use_kelly:
                n = _daemon_size(frac_in, fill_price, equity)
            else:
                alloc = min(fixed_notional, MAX_PER_TRADE)
                n = max(0, int(alloc / fill_price))
            if n <= 0:
                continue

            # Fee
            yes_cents = int(round(yes_price * 100))
            fee = kalshi_entry_fee(n, yes_cents, FEE_RATE)

            # PnL
            fee_per = fee / n if n > 0 else 0.0
            settlement_yes = row["settlement"] == 1.0
            pnl_per = no_pnl_per_contract(settlement_yes, fill_price, fee_per)
            pnl = pnl_per * n

            # Verify settlement
            if not row["settlement_verified"]:
                result.settlement_mismatches += 1

            _, tier_name = _kelly_tier(frac_in)

            result.trades.append(DaemonTrade(
                event_date=d,
                ticker=row["ticker"],
                city=row["city"],
                frac_in=frac_in,
                yes_price=yes_price,
                no_price=no_mid,
                fill_price=fill_price,
                settlement=row["settlement"],
                settlement_verified=row["settlement_verified"],
                n_contracts=n,
                fee=fee,
                pnl=pnl,
                kelly_tier=tier_name,
            ))

            equity += pnl

    return result


# ═══════════════════════════════════════════════
#  Reporting helpers
# ═══════════════════════════════════════════════

def print_result(r: BacktestResult, indent: str = "  ") -> None:
    """Print a compact summary of one backtest result."""
    print(f"{indent}Trades: {r.n_trades}  |  Wins: {r.n_wins}  |  "
          f"Hit: {r.hit_rate:.1%}  |  PnL: ${r.total_pnl:,.2f}")
    print(f"{indent}EV/trade: ${r.ev_per_trade:.4f}  |  "
          f"Avg win: ${r.avg_win:.4f}  |  Avg loss: ${r.avg_loss:.4f}  |  "
          f"PF: {r.profit_factor:.2f}")
    print(f"{indent}Sharpe (trading-days, sqrt252): {r.sharpe_trading_days():.3f}")


def print_comparison(label: str, train: BacktestResult, test: BacktestResult,
                     random_test: BacktestResult | None = None) -> None:
    """Print train vs test comparison."""
    print(f"\n  --- {label} ---")
    hdr = f"  {'Period':<14s} {'Trades':>6s} {'Hit%':>6s} {'EV/trade':>10s} {'PnL':>10s} {'Sharpe':>7s}"
    print(hdr)
    print(f"  {'-' * 60}")
    for name, r in [("TRAIN (IS)", train), ("TEST (OOS)", test)]:
        print(f"  {name:<14s} {r.n_trades:>6d} {r.hit_rate:>5.1%} "
              f"${r.ev_per_trade:>9.4f} ${r.total_pnl:>9.2f} "
              f"{r.sharpe_trading_days():>7.3f}")
    if random_test is not None:
        print(f"  {'Random OOS':<14s} {random_test.n_trades:>6d} {random_test.hit_rate:>5.1%} "
              f"${random_test.ev_per_trade:>9.4f} ${random_test.total_pnl:>9.2f} "
              f"{random_test.sharpe_trading_days():>7.3f}")
    if train.hit_rate > 0:
        decay = 1.0 - test.hit_rate / train.hit_rate
        print(f"  Hit rate decay: {decay:+.1%} "
              f"({train.hit_rate:.1%} -> {test.hit_rate:.1%})")


# ═══════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Daemon strategy backtest - OOS and walk-forward analysis")
    parser.add_argument("--bankroll", type=float, default=708.0)
    args = parser.parse_args()
    bankroll = args.bankroll

    print("=" * 70)
    print("  DAEMON STRATEGY BACKTEST")
    print("  Filter: frac_in >= 0.50, YES < 30c, B-only, NO-only")
    print(f"  Sizing: Kelly-by-tier (3/4/6% equity), bankroll=${bankroll:.0f}")
    print("=" * 70)

    # ── Load data ──
    print("\n[1] Loading data...")
    ensemble, markets = load_data()
    print(f"    {len(ensemble)} cities, {len(markets)} settled markets")

    # ── Score all contracts ──
    print("\n[2] Scoring all B contracts with YES < 30c...")
    scored = score_all_dates(ensemble, markets)
    n_dates = scored["event_date"].nunique()
    print(f"    {len(scored)} scored contracts across {n_dates} dates")
    print(f"    frac_in distribution: "
          f"mean={scored['frac_in'].mean():.3f}, "
          f"median={scored['frac_in'].median():.3f}, "
          f">=0.50: {(scored['frac_in'] >= 0.50).sum()}")

    daemon_universe = scored[scored["frac_in"] >= MIN_FRAC_IN]
    n_daemon = len(daemon_universe)
    n_daemon_dates = daemon_universe["event_date"].nunique()
    print(f"    Daemon filter passes: {n_daemon} trades across {n_daemon_dates} dates")
    print(f"    Avg trades/day: {n_daemon / n_daemon_dates:.1f}" if n_daemon_dates > 0 else "")

    if n_daemon < 30:
        print("\n  *** WARNING: Only %d qualifying trades. Statistics are unreliable. ***" % n_daemon)

    # ═══════════════════════════════════════
    # A. FULL SAMPLE (IN-SAMPLE -- CIRCULAR)
    # ═══════════════════════════════════════
    print("\n" + "=" * 70)
    print("  A. FULL SAMPLE (IN-SAMPLE -- do NOT trust these numbers)")
    print("     The filter was chosen AFTER seeing this data.")
    print("=" * 70)

    r_full = run_daemon_replay(scored, bankroll=bankroll, slippage_adder=0.005,
                               label="full_sample_kelly")
    print_result(r_full)

    # Settlement integrity
    verified = sum(1 for t in r_full.trades if t.settlement_verified)
    print(f"  Settlement verified: {verified}/{r_full.n_trades} "
          f"({verified/r_full.n_trades*100:.0f}%)" if r_full.n_trades > 0 else "")

    # Tier breakdown
    print(f"\n  Kelly tier breakdown:")
    print(f"  {'Tier':<14s} {'N':>5s} {'Hit%':>6s} {'PnL':>10s}")
    print(f"  {'-' * 38}")
    for tier, d in r_full.tier_breakdown().items():
        print(f"  {tier:<14s} {d['n']:>5d} {d['hit']:>5.1%} ${d['pnl']:>9.2f}")

    # frac_in bucket breakdown
    print(f"\n  frac_in breakdown:")
    print(f"  {'Bucket':<14s} {'N':>5s} {'Hit%':>6s} {'PnL':>10s}")
    print(f"  {'-' * 38}")
    for bucket, d in r_full.frac_in_histogram().items():
        print(f"  {bucket:<14s} {d['n']:>5d} {d['hit']:>5.1%} ${d['pnl']:>9.2f}")

    # City breakdown
    print(f"\n  City breakdown (top 10):")
    print(f"  {'City':<16s} {'N':>5s} {'Hit%':>6s} {'PnL':>10s}")
    print(f"  {'-' * 40}")
    for i, (city, d) in enumerate(r_full.city_breakdown().items()):
        if i >= 10:
            break
        print(f"  {city:<16s} {d['n']:>5d} {d['hit']:>5.1%} ${d['pnl']:>9.2f}")

    # ═══════════════════════════════════════
    # B. TEMPORAL OOS SPLITS
    # ═══════════════════════════════════════
    print("\n" + "=" * 70)
    print("  B. TEMPORAL OUT-OF-SAMPLE SPLITS")
    print("     Train stats are in-sample. TEST is the honest estimate.")
    print("=" * 70)

    all_dates = sorted(scored["event_date"].unique())
    n_total = len(all_dates)

    for split_name, train_frac in [("50/50", 0.50), ("60/40", 0.60), ("70/30", 0.70)]:
        split_idx = int(n_total * train_frac)
        split_date = all_dates[split_idx]
        train_scored = scored[scored["event_date"] <= split_date]
        test_scored = scored[scored["event_date"] > split_date]

        r_train = run_daemon_replay(train_scored, bankroll=bankroll, label=f"train_{split_name}")
        r_test = run_daemon_replay(test_scored, bankroll=bankroll, label=f"test_{split_name}")

        np.random.seed(42)
        r_rand = run_daemon_replay(test_scored, bankroll=bankroll, use_random=True,
                                   label=f"random_{split_name}")

        print_comparison(
            f"{split_name} split at {split_date} "
            f"(train={len(train_scored)} test={len(test_scored)})",
            r_train, r_test, r_rand,
        )

    # ═══════════════════════════════════════
    # C. WALK-FORWARD (5 expanding folds)
    # ═══════════════════════════════════════
    print("\n" + "=" * 70)
    print("  C. WALK-FORWARD ANALYSIS (5 expanding folds)")
    print("     Each fold uses all prior data as 'training' context.")
    print("     Filter thresholds are FIXED (not re-optimized per fold).")
    print("=" * 70)

    n_folds = 5
    fold_size = n_total // n_folds
    fold_results = []

    print(f"\n  {'Fold':>4s}  {'Test Period':<28s} {'N':>5s} {'Hit%':>6s} "
          f"{'EV/trade':>10s} {'PnL':>10s} {'Sharpe':>7s}")
    print(f"  {'-' * 75}")

    for fold in range(n_folds):
        fold_start = all_dates[fold * fold_size]
        fold_end = all_dates[min((fold + 1) * fold_size - 1, n_total - 1)]
        fold_scored = scored[
            (scored["event_date"] >= fold_start) & (scored["event_date"] <= fold_end)
        ]

        r_fold = run_daemon_replay(fold_scored, bankroll=bankroll, label=f"fold_{fold}")
        fold_results.append(r_fold)

        period = f"{fold_start} to {fold_end}"
        print(f"  {fold+1:>4d}  {period:<28s} {r_fold.n_trades:>5d} "
              f"{r_fold.hit_rate:>5.1%} ${r_fold.ev_per_trade:>9.4f} "
              f"${r_fold.total_pnl:>9.2f} {r_fold.sharpe_trading_days():>7.3f}")

    hit_rates = [r.hit_rate for r in fold_results if r.n_trades > 0]
    sharpes = [r.sharpe_trading_days() for r in fold_results if r.n_trades > 0]
    n_trades_list = [r.n_trades for r in fold_results]

    print(f"\n  Walk-forward summary:")
    print(f"    Folds with trades: {sum(1 for n in n_trades_list if n > 0)}/{n_folds}")
    if hit_rates:
        print(f"    Hit rate: min={min(hit_rates):.1%} max={max(hit_rates):.1%} "
              f"mean={np.mean(hit_rates):.1%} std={np.std(hit_rates):.1%}")
        print(f"    All folds positive hit > 50%: {all(h > 0.50 for h in hit_rates)}")
    if sharpes:
        print(f"    Sharpe: min={min(sharpes):.3f} max={max(sharpes):.3f} "
              f"mean={np.mean(sharpes):.3f}")
        print(f"    All folds positive Sharpe: {all(s > 0 for s in sharpes)}")

    # ═══════════════════════════════════════
    # D. RANDOM BASELINE (same universe)
    # ═══════════════════════════════════════
    print("\n" + "=" * 70)
    print("  D. RANDOM NO BASELINE (same YES < 30c universe)")
    print("     Tests whether the signal adds value beyond the universe bias.")
    print("=" * 70)

    np.random.seed(42)
    r_random_full = run_daemon_replay(scored, bankroll=bankroll, use_random=True,
                                      label="random_full")

    print(f"\n  {'Strategy':<20s} {'N':>6s} {'Hit%':>6s} {'EV/trade':>10s} "
          f"{'PnL':>10s} {'Sharpe':>7s}")
    print(f"  {'-' * 65}")
    for name, r in [("Daemon (frac_in)", r_full), ("Random NO", r_random_full)]:
        print(f"  {name:<20s} {r.n_trades:>6d} {r.hit_rate:>5.1%} "
              f"${r.ev_per_trade:>9.4f} ${r.total_pnl:>9.2f} "
              f"{r.sharpe_trading_days():>7.3f}")
    delta_hit = r_full.hit_rate - r_random_full.hit_rate
    print(f"\n  Incremental hit rate: {delta_hit:+.1%}")
    print(f"  Incremental EV/trade: ${r_full.ev_per_trade - r_random_full.ev_per_trade:+.4f}")

    # ═══════════════════════════════════════
    # E. EXECUTION SENSITIVITY
    # ═══════════════════════════════════════
    print("\n" + "=" * 70)
    print("  E. EXECUTION SENSITIVITY (4 slippage modes)")
    print("     The daemon crosses the spread. Reality is between base and strict.")
    print("=" * 70)

    print(f"\n  {'Mode':<14s} {'Slip':>6s} {'N':>6s} {'Hit%':>6s} {'EV/trade':>10s} "
          f"{'PnL':>10s} {'Sharpe':>7s}")
    print(f"  {'-' * 65}")
    mode_results = {}
    for mode, slip in SLIPPAGE_MODES.items():
        r_mode = run_daemon_replay(scored, bankroll=bankroll, slippage_adder=slip,
                                   label=f"slip_{mode}")
        mode_results[mode] = r_mode
        print(f"  {mode:<14s} {slip*100:>5.1f}c {r_mode.n_trades:>6d} "
              f"{r_mode.hit_rate:>5.1%} ${r_mode.ev_per_trade:>9.4f} "
              f"${r_mode.total_pnl:>9.2f} {r_mode.sharpe_trading_days():>7.3f}")

    # Also show fixed-notional for comparison
    print(f"\n  Fixed-notional ($25) comparison (base slippage):")
    r_fixed = run_daemon_replay(scored, bankroll=bankroll, slippage_adder=0.005,
                                use_kelly=False, fixed_notional=25.0,
                                label="fixed_notional")
    print(f"  Fixed $25:     {r_fixed.n_trades:>6d} {r_fixed.hit_rate:>5.1%} "
          f"${r_fixed.ev_per_trade:>9.4f} ${r_fixed.total_pnl:>9.2f} "
          f"{r_fixed.sharpe_trading_days():>7.3f}")

    # ═══════════════════════════════════════
    # VERDICT
    # ═══════════════════════════════════════
    print("\n" + "=" * 70)
    print("  INTEGRITY SUMMARY")
    print("=" * 70)
    print(f"  Settlement verified: {verified}/{r_full.n_trades}")
    print(f"  Settlement mismatches: {r_full.settlement_mismatches}")
    print(f"  Data range: {all_dates[0]} to {all_dates[-1]} ({n_total} dates)")
    print(f"  Daemon filter trades: {n_daemon} across {n_daemon_dates} dates")
    print()
    print("  CAVEATS (must discount results by these):")
    print("  1. Filter (0.50, 30c) is IN-SAMPLE -- only OOS folds are meaningful")
    print("  2. snapshot_yes_price != daemon's execution price (timing mismatch)")
    print("  3. Kelly tier sizes are in-sample derived")
    print("  4. No market impact modeled")
    print("  5. Profitability depends entirely on execution cost assumptions")
    print("=" * 70)

    # ── Save results ──
    out_dir = ROOT / "data" / "daemon"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "daemon_backtest_results.json"

    # Build the 70/30 OOS result for the summary
    split_70 = int(n_total * 0.70)
    split_date_70 = all_dates[split_70]
    test_70 = scored[scored["event_date"] > split_date_70]
    r_oos_70 = run_daemon_replay(test_70, bankroll=bankroll, label="oos_70_30")

    summary = {
        "strategy": "daemon_frac_in_v3",
        "filter": {"min_frac_in": MIN_FRAC_IN, "max_yes_price": MAX_YES_PRICE},
        "bankroll": bankroll,
        "data_range": f"{all_dates[0]} to {all_dates[-1]}",
        "n_dates": n_total,
        "full_sample_IS": {
            "n_trades": r_full.n_trades,
            "hit_rate": round(r_full.hit_rate, 4),
            "ev_per_trade": round(r_full.ev_per_trade, 6),
            "total_pnl": round(r_full.total_pnl, 2),
            "sharpe": round(r_full.sharpe_trading_days(), 4),
            "WARNING": "IN-SAMPLE -- circular, do not trust",
        },
        "oos_70_30": {
            "split_date": str(split_date_70),
            "n_trades": r_oos_70.n_trades,
            "hit_rate": round(r_oos_70.hit_rate, 4),
            "ev_per_trade": round(r_oos_70.ev_per_trade, 6),
            "total_pnl": round(r_oos_70.total_pnl, 2),
            "sharpe": round(r_oos_70.sharpe_trading_days(), 4),
        },
        "walk_forward": {
            "n_folds": n_folds,
            "hit_rates": [round(h, 4) for h in hit_rates],
            "sharpes": [round(s, 4) for s in sharpes],
            "trades_per_fold": n_trades_list,
            "all_positive_sharpe": all(s > 0 for s in sharpes) if sharpes else False,
        },
        "execution_sensitivity": {
            mode: {
                "slippage_cents": round(slip * 100, 1),
                "n_trades": r.n_trades,
                "hit_rate": round(r.hit_rate, 4),
                "ev_per_trade": round(r.ev_per_trade, 6),
                "total_pnl": round(r.total_pnl, 2),
                "sharpe": round(r.sharpe_trading_days(), 4),
            }
            for mode, (slip, r) in zip(
                SLIPPAGE_MODES.keys(),
                [(s, mode_results[m]) for m, s in SLIPPAGE_MODES.items()],
            )
        },
        "random_baseline": {
            "n_trades": r_random_full.n_trades,
            "hit_rate": round(r_random_full.hit_rate, 4),
            "incremental_hit_rate": round(delta_hit, 4),
        },
        "caveats": [
            "Filter thresholds are in-sample (chosen after seeing data)",
            "Price timing mismatch (snapshot vs daemon execution time)",
            "Kelly tier sizes are in-sample derived",
            "No market impact modeled",
        ],
    }

    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\n  Results saved to {out_path}")


if __name__ == "__main__":
    main()
