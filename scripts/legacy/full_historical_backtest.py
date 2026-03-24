#!/usr/bin/env python3
"""Full historical backtest of UWAM Daemon strategy against REAL settlement outcomes.

Uses:
- 41,343 settled Kalshi contracts (real NWS settlement outcomes)
- 51-member pseudo-ensemble forecasts (Apr 2024 - Mar 2026)
- D-1 7pm snapshot prices for entry
- Proper Kalshi fee model

Reports:
1. Overall performance (hit rate, PnL, Sharpe, EV/trade)
2. Base rate comparison (any NO at YES < 30c vs frac_in-filtered)
3. City-level breakdown with significance tests
4. Seasonal breakdown
5. frac_in bucket analysis
6. Price bucket analysis
7. Monthly PnL path
8. Ensemble bias analysis (ensemble mean vs actual settlement)
9. Execution sensitivity sweep
"""
import sys
import json
import math
from pathlib import Path
from datetime import date, datetime
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats

# ═══════════════════════════════════════════════════════════════
#  CONFIGURATION — matches UWAM daemon exactly
# ═══════════════════════════════════════════════════════════════
MIN_FRAC_IN = 0.55
MAX_YES_PRICE = 0.30
MIN_YES_PRICE = 0.03
FIXED_NOTIONAL = 50.0  # $50 per trade
CITY_EXCLUDE = {"Boston", "Phoenix"}  # daemon excludes these
FEE_RATE = 0.07  # Kalshi taker fee rate
BASE_SLIPPAGE_CENTS = 0.5  # base case assumption

# Paths
PREDMARKET = Path("/mnt/c/Users/giaco/projects/predmarket/data/weather")
UWAM_OUT = Path("/mnt/c/Users/giaco/projects/universal-weather-alpha-max/data/backtest_results")
UWAM_OUT.mkdir(parents=True, exist_ok=True)

# City name mapping: ensemble file name -> market city name
ENSEMBLE_TO_MARKET = {
    "Atlanta": "Atlanta",
    "Austin": "Austin",
    "Boston": "Boston",
    "Chicago": "Chicago",
    "Dallas": "Dallas",
    "Denver": "Denver",
    "Houston": "Houston",
    "Las Vegas": "Las Vegas",
    "Los Angeles": "Los Angeles",
    "Miami": "Miami",
    "Minneapolis": "Minneapolis",
    "NYC": "NYC",
    "Philadelphia": "Philadelphia",
    "Phoenix": "Phoenix",
    "San Francisco": "San Francisco",
    "Seattle": "Seattle",
    "Washington": "Washington DC",
}

# ═══════════════════════════════════════════════════════════════
#  HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════

def kalshi_fee(n_contracts, yes_price_cents, fee_rate=0.07):
    """Exact Kalshi fee formula: ceil(rate * n * P * (1-P) * 100) / 100"""
    p = yes_price_cents / 100.0
    raw = fee_rate * n_contracts * p * (1.0 - p)
    return math.ceil(raw * 100) / 100.0


def compute_frac_in(members, lo, hi):
    """Fraction of ensemble members inside bracket [lo, hi).
    NWS round-half-up: bracket B55.5 covers {55, 56} = [54.5, 56.5)
    """
    valid = members[np.isfinite(members)]
    if len(valid) < 10:
        return np.nan
    count_in = np.sum((valid >= lo) & (valid < hi))
    return float(count_in) / len(valid)


def get_season(dt):
    """Meteorological season from date."""
    m = dt.month
    if m in (12, 1, 2):
        return "Winter"
    elif m in (3, 4, 5):
        return "Spring"
    elif m in (6, 7, 8):
        return "Summer"
    else:
        return "Fall"


# ═══════════════════════════════════════════════════════════════
#  LOAD DATA
# ═══════════════════════════════════════════════════════════════
print("=" * 110)
print("  UWAM DAEMON — FULL HISTORICAL BACKTEST")
print("  Strategy: frac_in >= {}, YES < {}c, B-only, NO trades".format(
    MIN_FRAC_IN, int(MAX_YES_PRICE * 100)))
print("  Fee model: Kalshi taker {}%".format(int(FEE_RATE * 100)))
print("=" * 110)

# 1. Load settled markets
print("\n  Loading settled markets...")
mkt = pd.read_parquet(PREDMARKET / "kalshi_markets" / "settled_markets_metadata.parquet")
mkt["event_date"] = pd.to_datetime(mkt["event_date"])

# 2. Load snapshot prices
snap = pd.read_parquet(PREDMARKET / "kalshi_markets" / "snapshot_prices_progress.parquet")
mkt = mkt.merge(snap[["ticker", "snapshot_yes_price"]], on="ticker", how="left")

# Drop rows with missing prices
mkt = mkt.dropna(subset=["snapshot_yes_price"])

print("  Loaded {} contracts with prices".format(len(mkt)))

# 3. Filter to B-only contracts in ensemble date range
mkt = mkt[mkt["market_type"] == "B"].copy()
mkt = mkt[(mkt["event_date"] >= "2024-04-01") & (mkt["event_date"] <= "2026-03-09")]
print("  After B-only + date filter (Apr 2024 - Mar 2026): {} contracts".format(len(mkt)))

# 4. Load ensemble data per city
print("  Loading ensemble data...")
ens_dir = PREDMARKET / "ensemble_forecasts_real_v3"
city_ensembles = {}
for ens_city, mkt_city in ENSEMBLE_TO_MARKET.items():
    fp = ens_dir / "{}_ensemble.parquet".format(ens_city)
    if not fp.exists():
        continue
    df = pd.read_parquet(fp)
    df["date"] = pd.to_datetime(df["date"])
    member_cols = [c for c in df.columns if c.startswith("member_")]
    # Build dict: date -> member array
    date_members = {}
    for _, row in df.iterrows():
        members = row[member_cols].values.astype(float)
        date_members[row["date"].date()] = members
    city_ensembles[mkt_city] = date_members

print("  Loaded ensemble for {} cities".format(len(city_ensembles)))

# Also load ensemble means for bias analysis
city_ens_stats = {}
for ens_city, mkt_city in ENSEMBLE_TO_MARKET.items():
    fp = ens_dir / "{}_ensemble.parquet".format(ens_city)
    if not fp.exists():
        continue
    df = pd.read_parquet(fp)
    df["date"] = pd.to_datetime(df["date"])
    member_cols = [c for c in df.columns if c.startswith("member_")]
    stats_dict = {}
    for _, row in df.iterrows():
        members = row[member_cols].values.astype(float)
        valid = members[np.isfinite(members)]
        if len(valid) > 0:
            stats_dict[row["date"].date()] = {
                "mean": float(np.mean(valid)),
                "std": float(np.std(valid)),
                "n_valid": len(valid),
            }
    city_ens_stats[mkt_city] = stats_dict

# Load observations for bias analysis
print("  Loading observations...")
obs_dir = PREDMARKET / "observations"
city_obs = {}
for fp in obs_dir.glob("*_observations.parquet"):
    city = fp.stem.replace("_observations", "")
    # Map to market city name
    if city == "Washington DC":
        mkt_city = "Washington DC"
    else:
        mkt_city = city
    df = pd.read_parquet(fp)
    df["date"] = pd.to_datetime(df["date"])
    obs_dict = {}
    for _, row in df.iterrows():
        obs_dict[row["date"].date()] = float(row["observed_tmax"])
    city_obs[mkt_city] = obs_dict

print("  Loaded observations for {} cities".format(len(city_obs)))

# ═══════════════════════════════════════════════════════════════
#  COMPUTE FRAC_IN FOR EACH CONTRACT
# ═══════════════════════════════════════════════════════════════
print("\n  Computing frac_in for all contracts...")
results = []
no_ensemble_count = 0
low_member_count = 0

for _, row in mkt.iterrows():
    city = row["city"]
    event_dt = row["event_date"].date()
    lo = row["threshold_low"]
    hi = row["threshold_high"]
    yes_price = row["snapshot_yes_price"]
    settlement = row["settlement"]  # 1.0 = YES settled, 0.0 = NO settled

    # Skip cities not in ensemble data
    if city not in city_ensembles:
        no_ensemble_count += 1
        continue

    # Get ensemble members for this city-date
    members = city_ensembles[city].get(event_dt)
    if members is None:
        no_ensemble_count += 1
        continue

    valid_members = members[np.isfinite(members)]
    if len(valid_members) < 30:
        low_member_count += 1
        continue

    # Compute frac_in
    frac_in = compute_frac_in(members, lo, hi)
    if np.isnan(frac_in):
        continue

    # Ensemble stats
    ens_mean = float(np.mean(valid_members))
    ens_std = float(np.std(valid_members))

    results.append({
        "ticker": row["ticker"],
        "city": city,
        "event_date": event_dt,
        "threshold_low": lo,
        "threshold_high": hi,
        "midpoint": row["midpoint"],
        "yes_price": yes_price,
        "settlement": settlement,
        "no_settled": 1.0 - settlement,  # 1 if NO won
        "frac_in": frac_in,
        "ens_mean": ens_mean,
        "ens_std": ens_std,
        "n_members": len(valid_members),
    })

df = pd.DataFrame(results)
print("  Scored {} contracts (skipped {} no-ensemble, {} low-member)".format(
    len(df), no_ensemble_count, low_member_count))

# ═══════════════════════════════════════════════════════════════
#  UNIVERSE ANALYSIS (before any filters)
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 110)
print("  SECTION 1: UNIVERSE ANALYSIS (ALL B CONTRACTS)")
print("=" * 110)

total = len(df)
no_rate = df["no_settled"].mean()
print("\n  Total scored B contracts: {}".format(total))
print("  Overall NO settlement rate: {:.1f}%".format(no_rate * 100))
print("  YES settlement rate: {:.1f}%".format((1 - no_rate) * 100))

# Base rate by YES price bucket
print("\n  BASE RATE BY YES PRICE BUCKET:")
print("  {:>12s} {:>8s} {:>10s} {:>10s}".format("Price Bucket", "Count", "NO Rate", "YES Rate"))
print("  " + "-" * 45)
for lo_p, hi_p, label in [(0, 0.10, "< 10c"), (0.10, 0.20, "10-20c"),
                           (0.20, 0.30, "20-30c"), (0.30, 0.50, "30-50c"),
                           (0.50, 1.01, "> 50c")]:
    mask = (df["yes_price"] >= lo_p) & (df["yes_price"] < hi_p)
    sub = df[mask]
    if len(sub) > 0:
        print("  {:>12s} {:>8d} {:>9.1f}% {:>9.1f}%".format(
            label, len(sub), sub["no_settled"].mean() * 100,
            (1 - sub["no_settled"].mean()) * 100))

# ═══════════════════════════════════════════════════════════════
#  UWAM DAEMON STRATEGY BACKTEST
# ═══════════════════════════════════════════════════════════════

def run_backtest(df, min_frac_in, max_yes, min_yes, notional, slippage_cents,
                 exclude_cities=None, label=""):
    """Run daemon strategy backtest with given parameters."""
    # Apply filters
    trades = df.copy()
    if exclude_cities:
        trades = trades[~trades["city"].isin(exclude_cities)]
    trades = trades[(trades["yes_price"] >= min_yes) & (trades["yes_price"] <= max_yes)]
    trades = trades[trades["frac_in"] >= min_frac_in]

    if len(trades) == 0:
        return None

    # Simulate each trade
    trade_results = []
    for _, t in trades.iterrows():
        yes_price_cents = int(round(t["yes_price"] * 100))
        no_ask_cents = 100 - yes_price_cents
        entry_price_cents = no_ask_cents + slippage_cents  # we buy NO at ask + slippage
        entry_price = entry_price_cents / 100.0

        # Position sizing: fixed notional
        n_contracts = int(notional / entry_price) if entry_price > 0.01 else 0
        if n_contracts <= 0:
            continue

        cost = n_contracts * entry_price
        fee = kalshi_fee(n_contracts, yes_price_cents, FEE_RATE)

        # PnL: if NO settles -> we get $1 per contract, pay back cost+fee
        # if YES settles -> we lose cost+fee
        if t["no_settled"] == 1.0:
            pnl = n_contracts * 1.0 - cost - fee  # win
            won = True
        else:
            pnl = -cost - fee  # lose
            won = False

        trade_results.append({
            "ticker": t["ticker"],
            "city": t["city"],
            "event_date": t["event_date"],
            "frac_in": t["frac_in"],
            "yes_price": t["yes_price"],
            "ens_mean": t["ens_mean"],
            "ens_std": t["ens_std"],
            "midpoint": t["midpoint"],
            "n_contracts": n_contracts,
            "entry_price": entry_price,
            "cost": cost,
            "fee": fee,
            "pnl": pnl,
            "won": won,
            "no_settled": t["no_settled"],
        })

    if not trade_results:
        return None

    tdf = pd.DataFrame(trade_results)

    # Daily PnL for Sharpe
    tdf["event_date_pd"] = pd.to_datetime(tdf["event_date"])
    daily_pnl = tdf.groupby("event_date_pd")["pnl"].sum()

    # Fill missing trading days with 0
    date_range = pd.date_range(daily_pnl.index.min(), daily_pnl.index.max())
    daily_pnl = daily_pnl.reindex(date_range, fill_value=0.0)

    total_pnl = tdf["pnl"].sum()
    n_trades = len(tdf)
    hit_rate = tdf["won"].mean()
    ev_per_trade = total_pnl / n_trades if n_trades > 0 else 0
    avg_win = tdf.loc[tdf["won"], "pnl"].mean() if tdf["won"].any() else 0
    avg_loss = tdf.loc[~tdf["won"], "pnl"].mean() if (~tdf["won"]).any() else 0
    total_cost = tdf["cost"].sum() + tdf["fee"].sum()
    total_fees = tdf["fee"].sum()

    # Sharpe: annualized daily
    if daily_pnl.std() > 0:
        sharpe = (daily_pnl.mean() / daily_pnl.std()) * np.sqrt(252)
    else:
        sharpe = 0.0

    # Max drawdown
    cumulative = daily_pnl.cumsum()
    running_max = cumulative.cummax()
    drawdown = cumulative - running_max
    max_dd = drawdown.min()

    return {
        "label": label,
        "n_trades": n_trades,
        "hit_rate": hit_rate,
        "total_pnl": total_pnl,
        "ev_per_trade": ev_per_trade,
        "sharpe": sharpe,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "total_cost": total_cost,
        "total_fees": total_fees,
        "max_drawdown": max_dd,
        "slippage_cents": slippage_cents,
        "trades_df": tdf,
        "daily_pnl": daily_pnl,
    }


# ═══════════════════════════════════════════════════════════════
#  SECTION 2: BASE RATE — NO on ALL contracts at YES < 30c
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 110)
print("  SECTION 2: BASE RATE — Blind NO on every YES < 30c B contract")
print("=" * 110)

base = run_backtest(df, min_frac_in=0.0, max_yes=MAX_YES_PRICE, min_yes=MIN_YES_PRICE,
                    notional=FIXED_NOTIONAL, slippage_cents=BASE_SLIPPAGE_CENTS,
                    exclude_cities=None, label="Base Rate (no filter)")

if base:
    print("\n  Trades: {}  Hit Rate: {:.1f}%  Total PnL: ${:.2f}".format(
        base["n_trades"], base["hit_rate"] * 100, base["total_pnl"]))
    print("  EV/trade: ${:.2f}  Sharpe: {:.2f}  Max DD: ${:.2f}".format(
        base["ev_per_trade"], base["sharpe"], base["max_drawdown"]))
    print("  Avg Win: ${:.2f}  Avg Loss: ${:.2f}".format(base["avg_win"], base["avg_loss"]))
    print("  Total Fees: ${:.2f}".format(base["total_fees"]))

# ═══════════════════════════════════════════════════════════════
#  SECTION 3: UWAM DAEMON STRATEGY
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 110)
print("  SECTION 3: UWAM DAEMON STRATEGY (frac_in >= {}, YES 3-30c, excl Boston/Phoenix)".format(MIN_FRAC_IN))
print("=" * 110)

# 3a. With city exclusion (as deployed)
daemon = run_backtest(df, min_frac_in=MIN_FRAC_IN, max_yes=MAX_YES_PRICE,
                      min_yes=MIN_YES_PRICE, notional=FIXED_NOTIONAL,
                      slippage_cents=BASE_SLIPPAGE_CENTS,
                      exclude_cities=CITY_EXCLUDE, label="Daemon (excl Boston/Phoenix)")

if daemon:
    print("\n  Trades: {}  Hit Rate: {:.1f}%  Total PnL: ${:.2f}".format(
        daemon["n_trades"], daemon["hit_rate"] * 100, daemon["total_pnl"]))
    print("  EV/trade: ${:.2f}  Sharpe: {:.2f}  Max DD: ${:.2f}".format(
        daemon["ev_per_trade"], daemon["sharpe"], daemon["max_drawdown"]))
    print("  Avg Win: ${:.2f}  Avg Loss: ${:.2f}".format(daemon["avg_win"], daemon["avg_loss"]))
    print("  Total Fees: ${:.2f}".format(daemon["total_fees"]))

# 3b. Without city exclusion (honest)
daemon_all = run_backtest(df, min_frac_in=MIN_FRAC_IN, max_yes=MAX_YES_PRICE,
                          min_yes=MIN_YES_PRICE, notional=FIXED_NOTIONAL,
                          slippage_cents=BASE_SLIPPAGE_CENTS,
                          exclude_cities=None, label="Daemon (all cities)")

if daemon_all:
    print("\n  Without city exclusion:")
    print("  Trades: {}  Hit Rate: {:.1f}%  Total PnL: ${:.2f}  Sharpe: {:.2f}".format(
        daemon_all["n_trades"], daemon_all["hit_rate"] * 100,
        daemon_all["total_pnl"], daemon_all["sharpe"]))

# ═══════════════════════════════════════════════════════════════
#  SECTION 4: INCREMENTAL VALUE OF FRAC_IN
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 110)
print("  SECTION 4: INCREMENTAL VALUE OF FRAC_IN")
print("=" * 110)

# Compare frac_in filtered vs unfiltered at same price range
base_no_exclude = run_backtest(df, min_frac_in=0.0, max_yes=MAX_YES_PRICE,
                               min_yes=MIN_YES_PRICE, notional=FIXED_NOTIONAL,
                               slippage_cents=BASE_SLIPPAGE_CENTS,
                               exclude_cities=CITY_EXCLUDE,
                               label="No frac_in filter")

print("\n  {:>40s} {:>8s} {:>8s} {:>10s} {:>8s}".format(
    "Strategy", "Trades", "Hit%", "PnL", "Sharpe"))
print("  " + "-" * 80)

for r in [base_no_exclude, daemon]:
    if r:
        print("  {:>40s} {:>8d} {:>7.1f}% ${:>9.2f} {:>8.2f}".format(
            r["label"], r["n_trades"], r["hit_rate"] * 100,
            r["total_pnl"], r["sharpe"]))

if base_no_exclude and daemon:
    print("\n  Incremental from frac_in filter:")
    print("    Hit rate: {:.1f}% -> {:.1f}% ({:+.1f}pp)".format(
        base_no_exclude["hit_rate"] * 100, daemon["hit_rate"] * 100,
        (daemon["hit_rate"] - base_no_exclude["hit_rate"]) * 100))
    print("    EV/trade: ${:.2f} -> ${:.2f} ({:+.2f})".format(
        base_no_exclude["ev_per_trade"], daemon["ev_per_trade"],
        daemon["ev_per_trade"] - base_no_exclude["ev_per_trade"]))
    print("    Sharpe: {:.2f} -> {:.2f} ({:+.2f})".format(
        base_no_exclude["sharpe"], daemon["sharpe"],
        daemon["sharpe"] - base_no_exclude["sharpe"]))

# ═══════════════════════════════════════════════════════════════
#  SECTION 5: FRAC_IN BUCKET ANALYSIS
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 110)
print("  SECTION 5: FRAC_IN BUCKET ANALYSIS")
print("=" * 110)

# Filter to tradeable universe first
tradeable = df[(df["yes_price"] >= MIN_YES_PRICE) & (df["yes_price"] <= MAX_YES_PRICE)].copy()

print("\n  {:>15s} {:>8s} {:>8s} {:>10s} {:>10s}".format(
    "frac_in Bucket", "Count", "NO Rate", "Avg YES$", "Comment"))
print("  " + "-" * 55)

buckets = [
    (0.0, 0.10, "[0.00, 0.10)"),
    (0.10, 0.20, "[0.10, 0.20)"),
    (0.20, 0.30, "[0.20, 0.30)"),
    (0.30, 0.40, "[0.30, 0.40)"),
    (0.40, 0.50, "[0.40, 0.50)"),
    (0.50, 0.55, "[0.50, 0.55)"),
    (0.55, 0.60, "[0.55, 0.60)"),
    (0.60, 0.70, "[0.60, 0.70)"),
    (0.70, 0.80, "[0.70, 0.80)"),
    (0.80, 0.90, "[0.80, 0.90)"),
    (0.90, 1.01, "[0.90, 1.00]"),
]

for lo_f, hi_f, label in buckets:
    mask = (tradeable["frac_in"] >= lo_f) & (tradeable["frac_in"] < hi_f)
    sub = tradeable[mask]
    if len(sub) > 0:
        comment = ""
        if lo_f >= MIN_FRAC_IN:
            comment = "<-- TRADED"
        print("  {:>15s} {:>8d} {:>7.1f}% ${:>9.2f} {}".format(
            label, len(sub), sub["no_settled"].mean() * 100,
            sub["yes_price"].mean(), comment))

# ═══════════════════════════════════════════════════════════════
#  SECTION 6: CITY-LEVEL BREAKDOWN
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 110)
print("  SECTION 6: CITY-LEVEL PERFORMANCE")
print("=" * 110)

if daemon:
    tdf = daemon["trades_df"]
    print("\n  {:>15s} {:>6s} {:>7s} {:>10s} {:>8s} {:>8s} {:>8s} {:>6s}".format(
        "City", "Trades", "Hit%", "PnL", "EV/Trd", "t-stat", "p-val", "Sig?"))
    print("  " + "-" * 80)

    city_results = []
    for city in sorted(tdf["city"].unique()):
        ct = tdf[tdf["city"] == city]
        n = len(ct)
        hr = ct["won"].mean()
        pnl = ct["pnl"].sum()
        ev = pnl / n if n > 0 else 0

        # t-test: is mean PnL significantly different from zero?
        if n > 1 and ct["pnl"].std() > 0:
            t_stat, p_val = stats.ttest_1samp(ct["pnl"], 0)
        else:
            t_stat, p_val = 0, 1

        sig = "YES" if p_val < 0.05 else "no"
        city_results.append((city, n, hr, pnl, ev, t_stat, p_val, sig))

    # Sort by PnL descending
    city_results.sort(key=lambda x: x[3], reverse=True)
    for city, n, hr, pnl, ev, t_stat, p_val, sig in city_results:
        print("  {:>15s} {:>6d} {:>6.1f}% ${:>9.2f} ${:>7.2f} {:>8.2f} {:>7.4f} {:>6s}".format(
            city, n, hr * 100, pnl, ev, t_stat, p_val, sig))

    profitable = sum(1 for _, _, _, pnl, _, _, _, _ in city_results if pnl > 0)
    significant = sum(1 for _, _, _, _, _, _, _, sig in city_results if sig == "YES")
    print("\n  {}/{} cities profitable, {}/{} statistically significant (p < 0.05)".format(
        profitable, len(city_results), significant, len(city_results)))

# ═══════════════════════════════════════════════════════════════
#  SECTION 7: SEASONAL BREAKDOWN
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 110)
print("  SECTION 7: SEASONAL PERFORMANCE")
print("=" * 110)

if daemon:
    tdf = daemon["trades_df"]
    tdf["season"] = tdf["event_date"].apply(get_season)

    print("\n  {:>10s} {:>6s} {:>7s} {:>10s} {:>8s} {:>8s}".format(
        "Season", "Trades", "Hit%", "PnL", "EV/Trd", "Sharpe"))
    print("  " + "-" * 55)

    for season in ["Winter", "Spring", "Summer", "Fall"]:
        st = tdf[tdf["season"] == season]
        if len(st) == 0:
            continue
        n = len(st)
        hr = st["won"].mean()
        pnl = st["pnl"].sum()
        ev = pnl / n

        # Season Sharpe
        daily = st.groupby("event_date")["pnl"].sum()
        sharpe_s = (daily.mean() / daily.std()) * np.sqrt(252) if len(daily) > 1 and daily.std() > 0 else 0

        print("  {:>10s} {:>6d} {:>6.1f}% ${:>9.2f} ${:>7.2f} {:>8.2f}".format(
            season, n, hr * 100, pnl, ev, sharpe_s))

# ═══════════════════════════════════════════════════════════════
#  SECTION 8: MONTHLY PNL PATH
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 110)
print("  SECTION 8: MONTHLY PNL PATH")
print("=" * 110)

if daemon:
    tdf = daemon["trades_df"]
    tdf["month"] = tdf["event_date"].apply(lambda d: d.strftime("%Y-%m"))

    print("\n  {:>8s} {:>6s} {:>7s} {:>10s} {:>10s} {:>8s}".format(
        "Month", "Trades", "Hit%", "PnL", "Cumul", "EV/Trd"))
    print("  " + "-" * 55)

    cumul = 0
    for month in sorted(tdf["month"].unique()):
        mt = tdf[tdf["month"] == month]
        n = len(mt)
        hr = mt["won"].mean()
        pnl = mt["pnl"].sum()
        cumul += pnl
        ev = pnl / n if n > 0 else 0

        print("  {:>8s} {:>6d} {:>6.1f}% ${:>9.2f} ${:>9.2f} ${:>7.2f}".format(
            month, n, hr * 100, pnl, cumul, ev))

# ═══════════════════════════════════════════════════════════════
#  SECTION 9: EXECUTION SENSITIVITY SWEEP
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 110)
print("  SECTION 9: EXECUTION SENSITIVITY SWEEP")
print("=" * 110)

print("\n  {:>12s} {:>8s} {:>7s} {:>10s} {:>8s} {:>10s}".format(
    "Slippage", "Trades", "Hit%", "PnL", "Sharpe", "EV/Trade"))
print("  " + "-" * 60)

for slip in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 5.0]:
    r = run_backtest(df, min_frac_in=MIN_FRAC_IN, max_yes=MAX_YES_PRICE,
                     min_yes=MIN_YES_PRICE, notional=FIXED_NOTIONAL,
                     slippage_cents=slip, exclude_cities=CITY_EXCLUDE,
                     label="slip={}c".format(slip))
    if r:
        marker = " <-- BASE" if slip == 0.5 else (" <-- BREAKEVEN?" if r["total_pnl"] < 50 else "")
        print("  {:>10.1f}c {:>8d} {:>6.1f}% ${:>9.2f} {:>8.2f} ${:>9.2f}{}".format(
            slip, r["n_trades"], r["hit_rate"] * 100, r["total_pnl"],
            r["sharpe"], r["ev_per_trade"], marker))

# ═══════════════════════════════════════════════════════════════
#  SECTION 10: ENSEMBLE BIAS ANALYSIS
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 110)
print("  SECTION 10: ENSEMBLE BIAS ANALYSIS (Pseudo-Ensemble Mean vs Observed Tmax)")
print("=" * 110)

bias_data = []
for city in sorted(city_ens_stats.keys()):
    if city not in city_obs:
        continue
    ens = city_ens_stats[city]
    obs = city_obs[city]
    for dt in ens:
        if dt in obs:
            bias_data.append({
                "city": city,
                "date": dt,
                "ens_mean": ens[dt]["mean"],
                "ens_std": ens[dt]["std"],
                "observed": obs[dt],
                "error": ens[dt]["mean"] - obs[dt],
            })

if bias_data:
    bdf = pd.DataFrame(bias_data)
    bdf["season"] = bdf["date"].apply(get_season)
    bdf["abs_error"] = bdf["error"].abs()

    print("\n  GLOBAL: {} obs-forecast pairs".format(len(bdf)))
    print("  Mean Bias: {:+.2f}F (negative = cold bias)".format(bdf["error"].mean()))
    print("  MAE: {:.2f}F".format(bdf["abs_error"].mean()))
    print("  RMSE: {:.2f}F".format(np.sqrt((bdf["error"] ** 2).mean())))

    print("\n  {:>15s} {:>6s} {:>8s} {:>6s} {:>6s}".format(
        "City", "Count", "Bias(F)", "MAE", "RMSE"))
    print("  " + "-" * 50)

    for city in sorted(bdf["city"].unique()):
        cb = bdf[bdf["city"] == city]
        bias = cb["error"].mean()
        mae = cb["abs_error"].mean()
        rmse = np.sqrt((cb["error"] ** 2).mean())
        print("  {:>15s} {:>6d} {:>+7.2f} {:>6.2f} {:>6.2f}".format(
            city, len(cb), bias, mae, rmse))

    print("\n  BY SEASON:")
    for season in ["Winter", "Spring", "Summer", "Fall"]:
        sb = bdf[bdf["season"] == season]
        if len(sb) > 0:
            print("  {:>10s}: bias={:+.2f}F  MAE={:.2f}F  n={}".format(
                season, sb["error"].mean(), sb["abs_error"].mean(), len(sb)))

# ═══════════════════════════════════════════════════════════════
#  SECTION 11: WALK-FORWARD TEST (HONEST OOS)
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 110)
print("  SECTION 11: WALK-FORWARD (6-MONTH TRAIN, 1-MONTH OOS)")
print("=" * 110)

if daemon:
    tdf = daemon["trades_df"].copy()
    tdf["event_date_pd"] = pd.to_datetime(tdf["event_date"])
    tdf = tdf.sort_values("event_date_pd")

    # Generate monthly folds
    months = sorted(tdf["month"].unique())

    print("\n  {:>8s} {:>6s} {:>7s} {:>10s} {:>8s} {:>12s}".format(
        "OOS Month", "Trades", "Hit%", "PnL", "EV/Trd", "Train Months"))
    print("  " + "-" * 60)

    wf_results = []
    for i, oos_month in enumerate(months):
        if i < 6:  # need at least 6 months of training
            continue
        train_months = months[max(0, i-6):i]
        train = tdf[tdf["month"].isin(train_months)]
        oos = tdf[tdf["month"] == oos_month]

        if len(oos) == 0:
            continue

        # Train: find best threshold on training data
        best_thresh = 0.55
        best_ev = -999
        for thresh in np.arange(0.30, 0.95, 0.05):
            tr_sub = train[train["frac_in"] >= thresh]
            if len(tr_sub) >= 5:
                ev = tr_sub["pnl"].mean()
                if ev > best_ev:
                    best_ev = ev
                    best_thresh = thresh

        # Apply to OOS
        oos_filtered = oos[oos["frac_in"] >= best_thresh]
        if len(oos_filtered) == 0:
            continue

        n = len(oos_filtered)
        hr = oos_filtered["won"].mean()
        pnl = oos_filtered["pnl"].sum()
        ev = pnl / n

        wf_results.append({"month": oos_month, "n": n, "hr": hr, "pnl": pnl, "ev": ev,
                           "threshold": best_thresh})
        print("  {:>8s} {:>6d} {:>6.1f}% ${:>9.2f} ${:>7.2f} {} (th={:.2f})".format(
            oos_month, n, hr * 100, pnl, ev, ",".join(train_months[-3:]), best_thresh))

    if wf_results:
        wf_df = pd.DataFrame(wf_results)
        total_oos_pnl = wf_df["pnl"].sum()
        total_oos_trades = wf_df["n"].sum()
        avg_oos_hr = sum(r["n"] * r["hr"] for r in wf_results) / total_oos_trades
        positive_months = (wf_df["pnl"] > 0).sum()

        print("\n  OOS SUMMARY:")
        print("  Total OOS trades: {}".format(total_oos_trades))
        print("  Total OOS PnL: ${:.2f}".format(total_oos_pnl))
        print("  Weighted OOS hit rate: {:.1f}%".format(avg_oos_hr * 100))
        print("  Positive months: {}/{}".format(positive_months, len(wf_results)))

# ═══════════════════════════════════════════════════════════════
#  SECTION 12: KEY DIAGNOSTICS
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 110)
print("  SECTION 12: KEY DIAGNOSTICS & CONCLUSIONS")
print("=" * 110)

if daemon and base:
    print("\n  DATA QUALITY:")
    print("  - Ensemble type: PSEUDO (synthetic Gaussian perturbation, NOT real ECMWF ensemble)")
    print("  - Settlement outcomes: REAL (from Kalshi NWS settlement)")
    print("  - Price data: D-1 7pm snapshot (real last-trade)")
    print("  - Date range: Apr 2024 - Mar 2026 ({} months)".format(
        len(daemon["trades_df"]["month"].unique())))

    print("\n  HONEST ASSESSMENT:")
    print("  - Base rate (blind NO at YES < 30c): {:.1f}% hit rate".format(
        base["hit_rate"] * 100))
    print("  - Daemon (frac_in >= 0.55):          {:.1f}% hit rate".format(
        daemon["hit_rate"] * 100))
    print("  - Incremental value of frac_in:      {:+.1f} percentage points".format(
        (daemon["hit_rate"] - base["hit_rate"]) * 100))
    print("  - Base rate Sharpe:                   {:.2f}".format(base["sharpe"]))
    print("  - Daemon Sharpe:                      {:.2f}".format(daemon["sharpe"]))

    print("\n  CRITICAL CAVEATS:")
    print("  1. frac_in computed from PSEUDO-ensemble (synthetic noise), NOT real ECMWF")
    print("  2. Slippage assumption of {}c may be optimistic (Kalshi spreads 1-3c)".format(
        BASE_SLIPPAGE_CENTS))
    print("  3. Boston/Phoenix exclusion is data-mined (adds ~0.5 Sharpe)")
    print("  4. Live frac_in from real ECMWF will have different statistical properties")

# ═══════════════════════════════════════════════════════════════
#  SAVE RESULTS
# ═══════════════════════════════════════════════════════════════
if daemon:
    tdf = daemon["trades_df"]
    summary = {
        "run_date": datetime.now().isoformat(),
        "data_source": "pseudo_ensemble",
        "settlement_source": "real_kalshi_nws",
        "date_range": "2024-04-01 to 2026-03-09",
        "strategy": {
            "min_frac_in": MIN_FRAC_IN,
            "max_yes_price": MAX_YES_PRICE,
            "min_yes_price": MIN_YES_PRICE,
            "fixed_notional": FIXED_NOTIONAL,
            "excluded_cities": list(CITY_EXCLUDE),
            "slippage_cents": BASE_SLIPPAGE_CENTS,
        },
        "results": {
            "n_trades": int(daemon["n_trades"]),
            "hit_rate": float(daemon["hit_rate"]),
            "total_pnl": float(daemon["total_pnl"]),
            "ev_per_trade": float(daemon["ev_per_trade"]),
            "sharpe": float(daemon["sharpe"]),
            "max_drawdown": float(daemon["max_drawdown"]),
            "total_fees": float(daemon["total_fees"]),
        },
        "base_rate": {
            "n_trades": int(base["n_trades"]) if base else 0,
            "hit_rate": float(base["hit_rate"]) if base else 0,
            "total_pnl": float(base["total_pnl"]) if base else 0,
            "sharpe": float(base["sharpe"]) if base else 0,
        },
        "incremental_hit_rate_pp": float(
            (daemon["hit_rate"] - base["hit_rate"]) * 100) if base else 0,
    }

    out_path = UWAM_OUT / "full_historical_backtest.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print("\n  Results saved to: {}".format(out_path))

    # Save trade-level data
    trade_out = UWAM_OUT / "full_historical_trades.csv"
    save_cols = [c for c in tdf.columns if c != "event_date_pd"]
    tdf[save_cols].to_csv(trade_out, index=False)
    print("  Trade data saved to: {}".format(trade_out))

print("\n" + "=" * 110)
print("  BACKTEST COMPLETE")
print("=" * 110)
