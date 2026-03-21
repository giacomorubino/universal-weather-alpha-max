#!/usr/bin/env python3
"""Compare sizing methods: flat vs edge-weighted vs risk-adjusted."""
import sys
import math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import logging
logging.basicConfig(level=logging.WARNING)

from uwam.replay.engine import (
    load_ensemble_data, load_settled_markets, load_ensemble_data,
    ReplayResult, ReplayTrade, _kalshi_fee,
)
from uwam.features.geometry import compute_geometry_features

ens = load_ensemble_data()
mkts = load_settled_markets()

# We need a custom replay loop to test different sizing methods
# Reuse the scoring from the standard replay but vary sizing

ens_dates = set()
for city, df in ens.items():
    ens_dates.update(df["date"].unique())
mkts_range = mkts[(mkts["event_date"] >= min(ens_dates)) & (mkts["event_date"] <= max(ens_dates))]

# Pre-compute all scores for all contracts
print("Scoring all contracts...")
member_cols = [f"member_{i}" for i in range(51)]
all_scored = {}  # date -> list of (score, row_dict)

for d in sorted(mkts_range["event_date"].unique()):
    day = mkts_range[(mkts_range["event_date"] == d) &
                     (mkts_range["market_type"] == "B") &
                     (mkts_range["snapshot_yes_price"].between(0.03, 0.90)) &
                     (mkts_range["n_trades_before_7pm"] >= 2)]

    scored = []
    for _, row in day.iterrows():
        city = row["city"]
        if city not in ens:
            continue
        edf = ens[city]
        day_ens = edf[edf["date"] == d]
        if day_ens.empty:
            continue
        available = [c for c in member_cols if c in day_ens.columns]
        members = day_ens[available].values.flatten().astype(float)
        valid = members[np.isfinite(members)]
        if len(valid) < 30:
            continue
        feat = compute_geometry_features(members, row["threshold_low"],
                                         row["threshold_high"], "B", False)
        if feat is None:
            continue

        scored.append({
            "ticker": row["ticker"],
            "city": city,
            "frac_in": feat.frac_in,
            "yes_price": row["snapshot_yes_price"],
            "no_price": 1.0 - row["snapshot_yes_price"],
            "settlement": row["settlement"],
            "date": d,
        })

    scored.sort(key=lambda x: x["frac_in"], reverse=True)
    all_scored[d] = scored[:5]  # top 5

print(f"Scored {sum(len(v) for v in all_scored.values())} trades across {len(all_scored)} days")


def run_with_sizing(method, bankroll=1000.0, base_alloc=0.02):
    """Run replay with a specific sizing method."""
    equity = bankroll
    trades = []
    equity_curve = [equity]

    for d in sorted(all_scored.keys()):
        selected = all_scored[d]
        if not selected:
            equity_curve.append(equity)
            continue

        # Compute allocation for each trade based on method
        for s in selected:
            no_p = s["no_price"]
            yes_p = s["yes_price"]
            if no_p <= 0.01 or no_p >= 0.99:
                continue

            if method == "flat":
                # Same $ per trade regardless of price
                alloc = equity * base_alloc

            elif method == "edge_weighted":
                # More $ to trades with higher expected edge
                # Edge estimate: empirical hit rate by bucket minus no_price
                if no_p >= 0.90:
                    est_hit = 0.97
                elif no_p >= 0.80:
                    est_hit = 0.90
                elif no_p >= 0.70:
                    est_hit = 0.80
                elif no_p >= 0.60:
                    est_hit = 0.68
                else:
                    est_hit = 0.60
                edge = est_hit * yes_p - (1 - est_hit) * no_p
                if edge <= 0:
                    continue
                # Scale allocation by edge (normalize so avg ~= base_alloc)
                alloc = equity * base_alloc * (edge / 0.05)  # 0.05 is approx avg edge
                alloc = min(alloc, equity * 0.05)  # cap at 5%

            elif method == "risk_adjusted":
                # Same RISK per trade: allocate so max loss is constant
                # If max loss = equity * base_alloc, then:
                # n_contracts * no_price = equity * base_alloc
                # This is actually identical to flat allocation!
                # Instead: allocate so expected profit is constant
                # expected_profit = n * yes_price * hit_rate - n * no_price * (1-hit_rate)
                # For constant expected profit, allocate MORE to cheap NO (high yes_p)
                # alloc proportional to 1/yes_price (so cheap NO gets less capital)
                # Actually the reverse: proportional to yes_price (cheap NO gets more)
                alloc = equity * base_alloc * (yes_p / 0.20)  # normalize around 20c yes
                alloc = min(alloc, equity * 0.05)

            elif method == "inverse_risk":
                # Allocate LESS to expensive NO (where loss is bigger)
                # Size inversely proportional to NO price
                # Cheap NO (high NO price) → small position
                # Expensive NO (low NO price) → larger position
                alloc = equity * base_alloc * (0.80 / no_p)  # normalize around 80c
                alloc = min(alloc, equity * 0.05)

            elif method == "kelly_proper":
                # Proper Kelly: f = (p*b - q) / b where b = yes_p/no_p, p = hit rate
                if no_p >= 0.90:
                    est_hit = 0.97
                elif no_p >= 0.80:
                    est_hit = 0.90
                elif no_p >= 0.70:
                    est_hit = 0.80
                elif no_p >= 0.60:
                    est_hit = 0.68
                else:
                    est_hit = 0.60
                b = yes_p / no_p  # odds
                q = 1 - est_hit
                kelly_f = (est_hit * b - q) / b
                if kelly_f <= 0:
                    continue
                alloc = equity * kelly_f * 0.25  # quarter Kelly
                alloc = min(alloc, equity * 0.05)

            else:
                alloc = equity * base_alloc

            alloc = min(alloc, 200.0)
            n = int(alloc / no_p)
            if n <= 0:
                continue

            fee = _kalshi_fee(n, int(round(yes_p * 100)))
            cost = n * no_p
            slippage = cost * 1.0 / 10000

            if s["settlement"] == 0.0:
                pnl = n * yes_p - fee - slippage
            else:
                pnl = -cost - fee - slippage

            equity += pnl
            trades.append(ReplayTrade(
                date=d, ticker=s["ticker"], city=s["city"],
                market_type="B", midpoint=0, threshold_low=0, threshold_high=0,
                frac_in=s["frac_in"], score=s["frac_in"],
                yes_price=yes_p, no_price=no_p, settlement=s["settlement"],
                n_contracts=n, cost=cost, fee=fee, pnl=pnl, rank=0,
            ))

        equity_curve.append(equity)

    result = ReplayResult(trades=trades, bankroll=bankroll)
    result.equity_curve = equity_curve
    result.n_dates = len(all_scored)
    return result


# Run all methods
methods = {
    "Flat 2%": ("flat", 0.02),
    "Edge-weighted": ("edge_weighted", 0.02),
    "Risk-adjusted (more to cheap NO)": ("risk_adjusted", 0.02),
    "Inverse-risk (less to expensive NO)": ("inverse_risk", 0.02),
    "Proper quarter-Kelly": ("kelly_proper", 0.02),
}

results = {}
for name, (method, alloc) in methods.items():
    r = run_with_sizing(method, bankroll=1000, base_alloc=alloc)
    results[name] = r

print(f"\n{'='*95}")
print(f"  SIZING METHOD COMPARISON")
print(f"{'='*95}")
print(f"  {'Method':<38s} {'Trades':>7s} {'Sharpe':>7s} {'Hit%':>6s} {'PnL':>12s} "
      f"{'MaxDD':>6s} {'Final$':>10s}")
print(f"  {'-'*90}")

for name, r in results.items():
    final = r.equity_curve[-1] if r.equity_curve else 1000
    print(f"  {name:<38s} {r.n_trades:>7d} {r.sharpe:>7.3f} {r.hit_rate:>5.1%} "
          f"${r.total_pnl:>11,.2f} {r.max_drawdown_pct:>5.1f}% ${final:>9,.2f}")

# Detailed bucket analysis for each
print(f"\n{'='*95}")
print(f"  PnL BY PRICE BUCKET FOR EACH METHOD")
print(f"{'='*95}")

for name, r in results.items():
    print(f"\n  {name}:")
    for lo, hi, label in [(0.03, 0.15, "<15c YES"), (0.15, 0.30, "15-30c"),
                           (0.30, 0.50, "30-50c"), (0.50, 0.90, "50c+")]:
        trades = [t for t in r.trades if lo <= t.yes_price < hi]
        if not trades:
            continue
        pnl = sum(t.pnl for t in trades)
        hit = sum(1 for t in trades if t.pnl > 0) / len(trades)
        print(f"    {label:<10s} {len(trades):>5d} trades  {hit:>5.1%} hit  ${pnl:>10,.2f}")

print(f"\n{'='*95}")
