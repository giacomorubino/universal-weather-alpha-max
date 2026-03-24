#!/usr/bin/env python3
"""AM vs PM Trading Window Analysis.

Uses REAL Kalshi data ONLY:
- snapshot_yes_price = D-1 7pm last trade (PM window entry)
- last_price = final trade before settlement (proxy for price evolution)
- settlement = real Kalshi NWS settlement

CAVEAT: last_price is NOT a clean AM snapshot — it includes event-day info.
This shows price MIGRATION, not a clean AM backtest.
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

PREDMARKET = Path("/mnt/c/Users/giaco/projects/predmarket/data/weather")

def kalshi_fee(n, yp_cents):
    p = yp_cents / 100.0
    return math.ceil(0.07 * n * p * (1 - p) * 100) / 100.0

def simulate(df, price_col, slippage_cents=0, label=""):
    results = []
    for _, row in df.iterrows():
        yp = row[price_col]
        if yp < 0.05 or yp > 0.25:
            continue
        yc = int(round(yp * 100))
        no_price = (100 - yc + slippage_cents) / 100.0
        n = int(50.0 / no_price) if no_price > 0.01 else 0
        if n <= 0:
            continue
        cost = n * no_price
        fee = kalshi_fee(n, yc)
        pnl = (n - cost - fee) if row["no_settled"] == 1.0 else (-cost - fee)
        results.append({"pnl": pnl, "won": row["no_settled"] == 1.0, "date": row["event_date"]})
    rdf = pd.DataFrame(results)
    if len(rdf) == 0:
        return None
    daily = rdf.groupby("date")["pnl"].sum()
    dr = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(dr, fill_value=0.0)
    std = daily.std(ddof=1)
    sharpe = float(daily.mean() / std * np.sqrt(365)) if std > 0 else 0
    return {"label": label, "n": len(rdf), "hr": rdf["won"].mean(),
            "pnl": rdf["pnl"].sum(), "ev": rdf["pnl"].mean(), "sharpe": sharpe}

# Load REAL data
mkt = pd.read_parquet(PREDMARKET / "kalshi_markets" / "settled_markets_metadata.parquet")
snap = pd.read_parquet(PREDMARKET / "kalshi_markets" / "snapshot_prices_progress.parquet")
mkt = mkt.merge(snap[["ticker", "snapshot_yes_price"]], on="ticker", how="left")
mkt = mkt.dropna(subset=["snapshot_yes_price"])
mkt["event_date"] = pd.to_datetime(mkt["event_date"])
mkt = mkt[(mkt["market_type"] == "B") & (mkt["event_date"] >= "2024-04-01")]

mkt["last_price_dollars"] = mkt["last_price"] / 100.0
mkt["no_settled"] = 1.0 - mkt["settlement"]

tradeable = mkt[(mkt["snapshot_yes_price"] >= 0.05) & (mkt["snapshot_yes_price"] <= 0.25)].copy()
tradeable = tradeable[tradeable["last_price"] > 0]

print("=" * 100)
print("  PM vs AM PRICE DYNAMICS — Real Kalshi Data Only")
print("  PM = D-1 7pm snapshot (REAL) | Final = last trade before settlement (REAL)")
print("=" * 100)

print("\n  Contracts: {}".format(len(tradeable)))
print("  PM entry mean YES: {:.1f}c".format(tradeable["snapshot_yes_price"].mean() * 100))
print("  Final trade mean YES: {:.1f}c".format(tradeable["last_price_dollars"].mean() * 100))

# Price movement
tradeable["price_move"] = tradeable["last_price_dollars"] - tradeable["snapshot_yes_price"]
print("\n  PRICE MOVEMENT (PM evening -> final trade):")
print("  Mean: {:+.1f}c | Median: {:+.1f}c".format(
    tradeable["price_move"].mean() * 100, tradeable["price_move"].median() * 100))

# Split by outcome
no_won = tradeable[tradeable["no_settled"] == 1.0]
yes_won = tradeable[tradeable["no_settled"] == 0.0]

print("\n  When NO wins (we profit):")
print("    n={} | PM YES {:.1f}c -> Final YES {:.1f}c | Move {:+.1f}c".format(
    len(no_won), no_won["snapshot_yes_price"].mean()*100,
    no_won["last_price_dollars"].mean()*100, no_won["price_move"].mean()*100))

print("  When YES wins (we lose):")
print("    n={} | PM YES {:.1f}c -> Final YES {:.1f}c | Move {:+.1f}c".format(
    len(yes_won), yes_won["snapshot_yes_price"].mean()*100,
    yes_won["last_price_dollars"].mean()*100, yes_won["price_move"].mean()*100))

# Interpretation
print("\n  INTERPRETATION:")
no_move = no_won["price_move"].mean() * 100
yes_move = yes_won["price_move"].mean() * 100
if no_move < 0:
    print("  -> When we WIN: YES price FALLS {:+.1f}c from PM to settlement".format(no_move))
    print("     AM entry would see LOWER YES prices = we pay less for NO = better deal")
else:
    print("  -> When we WIN: YES price RISES {:+.1f}c from PM to settlement".format(no_move))
    print("     PM entry captures edge BEFORE price moves against us")

if yes_move > 0:
    print("  -> When we LOSE: YES price RISES {:+.1f}c = market was right to price higher".format(yes_move))
else:
    print("  -> When we LOSE: YES price FALLS {:+.1f}c = unusual".format(yes_move))

# Simulate both entries
print("\n" + "=" * 100)
print("  SIMULATED COMPARISON")
print("  CAVEAT: 'Final trade' includes event-day info — NOT a clean AM snapshot")
print("=" * 100)

pm_r = simulate(tradeable, "snapshot_yes_price", 0, "PM entry (D-1 7pm, 0c slip)")
am_r = simulate(tradeable, "last_price_dollars", 0, "Final-trade entry (proxy, 0c slip)")
pm_neg = simulate(tradeable, "snapshot_yes_price", -1, "PM entry (D-1 7pm, -1c slip)")

print("\n  {:>50s} {:>7s} {:>6s} {:>10s} {:>8s} {:>7s}".format(
    "Strategy", "Trades", "Hit%", "PnL", "EV/Trd", "Sharpe"))
print("  " + "-" * 95)

for r in [pm_r, pm_neg, am_r]:
    if r:
        print("  {:>50s} {:>7d} {:>5.1f}% ${:>9.2f} ${:>7.2f} {:>7.2f}".format(
            r["label"], r["n"], r["hr"]*100, r["pnl"], r["ev"], r["sharpe"]))

# Price migration by bucket
print("\n  PRICE MIGRATION BY PM ENTRY BUCKET:")
print("  {:>8s} {:>6s} {:>8s} {:>8s} {:>8s} {:>8s}".format(
    "PM YES", "Count", "PM YES", "Final", "Move", "NO Rate"))
print("  " + "-" * 55)
for lo, hi, label in [(5,10,"5-10c"), (10,15,"10-15c"), (15,20,"15-20c"), (20,25,"20-25c")]:
    sub = tradeable[(tradeable["snapshot_yes_price"]*100 >= lo) & (tradeable["snapshot_yes_price"]*100 < hi)]
    if len(sub) > 0:
        print("  {:>8s} {:>6d} {:>7.1f}c {:>7.1f}c {:>+7.1f}c {:>7.1f}%".format(
            label, len(sub), sub["snapshot_yes_price"].mean()*100,
            sub["last_price_dollars"].mean()*100,
            sub["price_move"].mean()*100, sub["no_settled"].mean()*100))

print("\n  CONCLUSION:")
print("  A proper AM test requires collecting D-0 morning snapshot prices going forward.")
print("  Based on price migration data, we can see HOW prices evolve but cannot backtest AM entry.")
print("=" * 100)
