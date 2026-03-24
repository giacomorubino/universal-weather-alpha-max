#!/usr/bin/env python3
"""Deep research into position sizing — honest walk-forward evaluation.

Tests 12 sizing strategies head-to-head, all walk-forward (no circularity).
Uses the honest threshold selection (0.55 converged) throughout.

Sizing strategies tested:

  FIXED NOTIONAL:
    1. Fixed $10 — ultra-conservative
    2. Fixed $25 — current default
    3. Fixed $50 — moderate
    4. Fixed $100 — aggressive

  PROPORTIONAL (% of equity):
    5. 2% of equity
    6. 3% of equity
    7. 5% of equity

  KELLY VARIANTS (correct binary formula: f* = (p-q)/(1-q)):
    8. Full Kelly (using walk-forward calibrated p_no)
    9. Half Kelly
   10. Quarter Kelly
   11. Eighth Kelly

  EDGE-WEIGHTED:
   12. Fixed base ($25) scaled by edge strength (EV_net / max_EV_net)

  CONSTANT-RISK:
   13. Target $X max loss per trade (size = target_loss / fill_price)

Key modelling considerations:
  - Binary outcomes: wins pay (1 - fill_price), losses cost fill_price
  - Fee structure: ceil(0.07 * n * P * (1-P) * 100) / 100
  - Slippage: 0.5c adder (base case)
  - Kelly probability: walk-forward isotonic calibrator (NOT full-sample)
  - Compounding: equity updates after each trade (path-dependent)
  - Drawdown: tracked for risk-adjusted comparison
"""
from __future__ import annotations

import sys
import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from uwam.features.geometry import compute_geometry_features
from uwam.contracts.semantics import kalshi_entry_fee, no_pnl_per_contract
from uwam.calibration.calibrator import DecreasingIsotonicCalibrator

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
SLIPPAGE = 0.005
FRAC_IN_THRESHOLD = 0.55  # honest walk-forward converged threshold
CITY_EXCLUDE = {"Boston", "Phoenix"}  # walk-forward excluded
MAX_PER_TRADE = 200.0
STARTING_BANKROLL = 708.0
MIN_TRAIN_MONTHS = 6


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
        if city in CITY_EXCLUDE:
            continue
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


@dataclass
class SizingResult:
    label: str
    trades: list = field(default_factory=list)
    equity_curve: list = field(default_factory=list)

    @property
    def n(self): return len(self.trades)
    @property
    def wins(self): return sum(1 for t in self.trades if t["pnl"] > 0)
    @property
    def hit(self): return self.wins / self.n if self.n > 0 else 0
    @property
    def total_pnl(self): return sum(t["pnl"] for t in self.trades)
    @property
    def ev(self): return self.total_pnl / self.n if self.n > 0 else 0
    @property
    def final_equity(self): return self.equity_curve[-1] if self.equity_curve else STARTING_BANKROLL

    def sharpe(self):
        if not self.trades:
            return 0.0
        daily = {}
        for t in self.trades:
            daily[t["date"]] = daily.get(t["date"], 0.0) + t["pnl"]
        pnls = list(daily.values())
        if len(pnls) < 2 or np.std(pnls, ddof=1) == 0:
            return 0.0
        return float(np.mean(pnls) / np.std(pnls, ddof=1) * np.sqrt(252))

    def max_drawdown(self):
        if not self.equity_curve:
            return 0.0
        peak = self.equity_curve[0]
        max_dd = 0.0
        for eq in self.equity_curve:
            peak = max(peak, eq)
            dd = (peak - eq) / peak if peak > 0 else 0
            max_dd = max(max_dd, dd)
        return max_dd

    def calmar(self):
        """Annualized return / max drawdown."""
        if not self.equity_curve or self.max_drawdown() == 0:
            return 0.0
        total_return = (self.final_equity - STARTING_BANKROLL) / STARTING_BANKROLL
        n_days = len(set(t["date"] for t in self.trades))
        if n_days == 0:
            return 0.0
        ann_return = total_return * (365 / max(n_days, 1))
        return ann_return / self.max_drawdown()


def run_sizing_strategy(
    scored_df, strategy_name, size_fn, bankroll=STARTING_BANKROLL
):
    """Run a sizing strategy with compounding equity.

    size_fn(equity, frac_in, fill_price, yes_price, p_no) -> n_contracts
    """
    result = SizingResult(label=strategy_name)
    equity = bankroll

    qualifying = scored_df[scored_df["frac_in"] >= FRAC_IN_THRESHOLD].copy()
    qualifying = qualifying.sort_values(["event_date", "frac_in"], ascending=[True, False])

    for _, row in qualifying.iterrows():
        fill_price = min(row["no_price"] + SLIPPAGE, 0.99)
        if fill_price <= 0.01:
            continue

        yes_price = row["yes_price"]
        frac_in = row["frac_in"]

        # p_no from row metadata (set by caller if using calibrator)
        p_no = row.get("p_no", None)

        n = size_fn(equity, frac_in, fill_price, yes_price, p_no)
        n = min(n, int(MAX_PER_TRADE / fill_price))  # hard cap
        if n <= 0:
            continue

        # Ensure we don't bet more than we have
        cost = n * fill_price
        if cost > equity * 0.95:  # don't risk more than 95% of equity
            n = max(0, int(equity * 0.95 / fill_price))
            if n <= 0:
                continue

        yes_cents = int(round(yes_price * 100))
        fee = kalshi_entry_fee(n, yes_cents, FEE_RATE)
        fee_per = fee / n
        settlement_yes = row["settlement"] == 1.0
        pnl = no_pnl_per_contract(settlement_yes, fill_price, fee_per) * n

        equity += pnl
        if equity <= 0:
            equity = 0.01  # bankruptcy

        result.trades.append({
            "date": row["event_date"], "ticker": row["ticker"],
            "city": row["city"], "frac_in": frac_in,
            "n": n, "fill_price": fill_price, "pnl": pnl,
            "equity_after": equity,
        })
        result.equity_curve.append(equity)

    return result


def main():
    print("=" * 110)
    print("  POSITION SIZING DEEP RESEARCH — Honest Walk-Forward Evaluation")
    print(f"  Threshold: {FRAC_IN_THRESHOLD} (walk-forward converged)")
    print(f"  Bankroll: ${STARTING_BANKROLL:.0f} | Slippage: {SLIPPAGE*100:.1f}c | Excluded: {CITY_EXCLUDE}")
    print("=" * 110)

    print("\n[1] Loading data...")
    ensemble, markets = load_data()
    scored = score_all(ensemble, markets)
    print(f"    {len(scored)} scored, {(scored['frac_in'] >= FRAC_IN_THRESHOLD).sum()} qualifying")

    # Walk-forward: use only OOS months (skip first 6 months training)
    all_dates = sorted(scored["event_date"].unique())
    months = set()
    for d in all_dates:
        months.add((d.year, d.month))
    months = sorted(months)

    if len(months) <= MIN_TRAIN_MONTHS:
        print("Not enough data for walk-forward")
        return

    oos_start_month = months[MIN_TRAIN_MONTHS]
    oos_start_date = date(oos_start_month[0], oos_start_month[1], 1)
    scored_oos = scored[scored["event_date"] >= oos_start_date].copy()
    scored_train = scored[scored["event_date"] < oos_start_date].copy()

    print(f"    OOS period: {oos_start_date} onwards ({len(scored_oos)} contracts)")

    # Fit walk-forward calibrator on training data for Kelly strategies
    print("\n[2] Fitting walk-forward calibrator on training data...")
    calibrator = DecreasingIsotonicCalibrator()
    train_frac = scored_train["frac_in"].values
    train_settle = scored_train["settlement"].values
    cal_result = calibrator.fit(train_frac, train_settle, n_bootstrap=0)
    print(f"    global_yes_rate={cal_result.global_yes_rate:.3f}")

    # Add calibrated p_no to OOS data
    scored_oos = scored_oos.copy()
    p_yes_arr = calibrator.predict(scored_oos["frac_in"].values)
    scored_oos["p_no"] = 1.0 - p_yes_arr

    # ═══ DEFINE SIZING STRATEGIES ═══

    def fixed(amount):
        def fn(equity, frac_in, fill_price, yes_price, p_no):
            return max(0, int(min(amount, MAX_PER_TRADE) / fill_price))
        return fn

    def proportional(pct):
        def fn(equity, frac_in, fill_price, yes_price, p_no):
            alloc = equity * (pct / 100.0)
            return max(0, int(min(alloc, MAX_PER_TRADE) / fill_price))
        return fn

    def kelly(fraction, use_calibrator=True):
        """Correct binary Kelly: f* = (p-q)/(1-q), scaled by fraction."""
        def fn(equity, frac_in, fill_price, yes_price, p_no):
            if p_no is None or p_no <= fill_price:
                return 0
            # Correct Kelly for binary NO contract
            kelly_f = (p_no - fill_price) / (1.0 - fill_price)
            if kelly_f <= 0:
                return 0
            # Apply fraction and EV threshold
            f_actual = fraction * kelly_f
            # Check EV net of fees (1 contract for fee estimate)
            yes_cents = int(round(yes_price * 100))
            fee_est = kalshi_entry_fee(1, yes_cents, FEE_RATE)
            ev_net = p_no - fill_price - fee_est
            if ev_net < 0.01:  # minimum $0.01 EV after fees
                return 0
            alloc = min(f_actual * equity, MAX_PER_TRADE)
            return max(0, int(alloc / fill_price))
        return fn

    def edge_weighted(base_amount):
        """Scale fixed base by relative edge strength."""
        def fn(equity, frac_in, fill_price, yes_price, p_no):
            if p_no is None or p_no <= fill_price:
                # Fallback: use frac_in as rough proxy
                edge = (frac_in - FRAC_IN_THRESHOLD) / (1.0 - FRAC_IN_THRESHOLD)
            else:
                edge = p_no - fill_price
            edge = max(0.0, min(edge, 0.3))  # clip
            scale = 0.5 + edge / 0.3  # range [0.5, 1.5]
            alloc = base_amount * scale
            return max(0, int(min(alloc, MAX_PER_TRADE) / fill_price))
        return fn

    def constant_risk(max_loss_dollars):
        """Size so max loss per trade = fixed dollar amount."""
        def fn(equity, frac_in, fill_price, yes_price, p_no):
            # Max loss on NO = n * fill_price (if YES settles)
            n = max(0, int(max_loss_dollars / fill_price))
            return min(n, int(MAX_PER_TRADE / fill_price))
        return fn

    def kelly_tier_legacy():
        """Legacy daemon Kelly tiers (for comparison)."""
        tiers = [(0.80, 0.06), (0.60, 0.04), (0.50, 0.03)]
        def fn(equity, frac_in, fill_price, yes_price, p_no):
            pct = 0.03
            for thresh, p in tiers:
                if frac_in >= thresh:
                    pct = p
                    break
            alloc = min(equity * pct, 150.0)
            return max(0, int(alloc / fill_price))
        return fn

    strategies = [
        ("Fixed $10", fixed(10)),
        ("Fixed $25", fixed(25)),
        ("Fixed $50", fixed(50)),
        ("Fixed $100", fixed(100)),
        ("Prop 2%", proportional(2)),
        ("Prop 3%", proportional(3)),
        ("Prop 5%", proportional(5)),
        ("Full Kelly", kelly(1.0)),
        ("Half Kelly", kelly(0.50)),
        ("Quarter Kelly", kelly(0.25)),
        ("Eighth Kelly", kelly(0.125)),
        ("Edge-weighted $25", edge_weighted(25)),
        ("Const risk $5", constant_risk(5)),
        ("Const risk $10", constant_risk(10)),
        ("Const risk $25", constant_risk(25)),
        ("Kelly tiers (legacy)", kelly_tier_legacy()),
    ]

    # ═══ RUN ALL ═══
    print(f"\n[3] Running {len(strategies)} sizing strategies (OOS only)...")
    print()

    results = []
    for name, fn in strategies:
        r = run_sizing_strategy(scored_oos, name, fn)
        results.append(r)

    # Sort by Sharpe
    results.sort(key=lambda r: r.sharpe(), reverse=True)

    # ═══ RESULTS TABLE ═══
    print("=" * 110)
    print("  SIZING STRATEGY COMPARISON — OOS Walk-Forward Results")
    print("  (Sorted by Sharpe ratio, all using honest 0.55 threshold, OOS data only)")
    print("=" * 110)
    print()
    print(f"  {'#':>2s} {'Strategy':<22s} {'Trades':>6s} {'Hit%':>5s} {'EV/tr':>7s} "
          f"{'PnL':>8s} {'Final$':>7s} {'Sharpe':>7s} {'MaxDD':>6s} {'Calmar':>7s} "
          f"{'AvgN':>5s} {'AvgCost':>7s}")
    print(f"  {'-' * 105}")

    for i, r in enumerate(results):
        avg_n = np.mean([t["n"] for t in r.trades]) if r.trades else 0
        avg_cost = np.mean([t["n"] * t["fill_price"] for t in r.trades]) if r.trades else 0
        dd_pct = r.max_drawdown() * 100

        marker = " <<<" if i == 0 else ""
        print(f"  {i+1:>2d} {r.label:<22s} {r.n:>6d} {r.hit:>4.1%} "
              f"${r.ev:>6.2f} ${r.total_pnl:>7.0f} ${r.final_equity:>6.0f} "
              f"{r.sharpe():>7.3f} {dd_pct:>5.1f}% {r.calmar():>7.2f} "
              f"{avg_n:>5.0f} ${avg_cost:>6.1f}{marker}")

    # ═══ ANALYSIS ═══
    print()
    print("=" * 110)
    print("  ANALYSIS")
    print("=" * 110)

    best = results[0]
    print(f"\n  Best risk-adjusted (Sharpe): {best.label} — Sharpe {best.sharpe():.3f}")

    # Best by total PnL
    by_pnl = sorted(results, key=lambda r: r.total_pnl, reverse=True)
    print(f"  Best by total PnL:           {by_pnl[0].label} — ${by_pnl[0].total_pnl:.0f}")

    # Best by Calmar (return/drawdown)
    by_calmar = sorted(results, key=lambda r: r.calmar(), reverse=True)
    print(f"  Best by Calmar ratio:        {by_calmar[0].label} — {by_calmar[0].calmar():.2f}")

    # Lowest drawdown
    by_dd = sorted(results, key=lambda r: r.max_drawdown())
    print(f"  Lowest max drawdown:         {by_dd[0].label} — {by_dd[0].max_drawdown()*100:.1f}%")

    # ═══ COMPOUNDING EFFECTS ═══
    print(f"\n  Compounding analysis (OOS period):")
    print(f"  {'Strategy':<22s} {'Start':>7s} {'End':>7s} {'Return':>7s} {'CAGR':>6s}")
    print(f"  {'-' * 55}")
    for r in results[:8]:
        ret = (r.final_equity - STARTING_BANKROLL) / STARTING_BANKROLL * 100
        # Approximate CAGR
        n_days = len(set(t["date"] for t in r.trades)) if r.trades else 1
        cagr = ((r.final_equity / STARTING_BANKROLL) ** (365 / max(n_days, 1)) - 1) * 100
        print(f"  {r.label:<22s} ${STARTING_BANKROLL:>6.0f} ${r.final_equity:>6.0f} "
              f"{ret:>+6.1f}% {cagr:>+5.0f}%")

    # ═══ KELLY CALIBRATION CHECK ═══
    print(f"\n  Kelly calibration check:")
    print(f"  Walk-forward calibrator global_yes_rate: {cal_result.global_yes_rate:.3f}")
    print(f"  → Implied global p_no: {1 - cal_result.global_yes_rate:.3f}")

    # Show p_no distribution for qualifying contracts
    qualifying_pno = scored_oos[scored_oos["frac_in"] >= FRAC_IN_THRESHOLD]["p_no"]
    if len(qualifying_pno) > 0:
        print(f"  Calibrated p_no for qualifying contracts:")
        print(f"    mean={qualifying_pno.mean():.3f} median={qualifying_pno.median():.3f} "
              f"min={qualifying_pno.min():.3f} max={qualifying_pno.max():.3f}")
        print(f"    Typical edge (p_no - fill_price): "
              f"~{qualifying_pno.mean() - 0.87:.3f} at avg fill ~87c")

    # ═══ RISK-RETURN FRONTIER ═══
    print(f"\n  Risk-Return Frontier:")
    print(f"  {'Strategy':<22s} {'Sharpe':>7s} {'MaxDD%':>7s} {'PnL':>8s} {'Trades':>6s} "
              f"{'Verdict':<20s}")
    print(f"  {'-' * 75}")

    for r in results:
        dd = r.max_drawdown() * 100
        if r.sharpe() >= 4.0 and dd < 15:
            verdict = "EXCELLENT"
        elif r.sharpe() >= 3.0 and dd < 25:
            verdict = "GOOD"
        elif r.sharpe() >= 2.0 and dd < 35:
            verdict = "ACCEPTABLE"
        elif r.sharpe() > 0:
            verdict = "MARGINAL"
        else:
            verdict = "AVOID"
        print(f"  {r.label:<22s} {r.sharpe():>7.3f} {dd:>6.1f}% ${r.total_pnl:>7.0f} "
              f"{r.n:>6d} {verdict:<20s}")

    print()
    print("=" * 110)
    print("  RECOMMENDATION")
    print("=" * 110)
    print()
    print("  The optimal sizing depends on your objective:")
    print("  - Maximum risk-adjusted return (Sharpe): see #1 above")
    print("  - Maximum absolute PnL: requires compounding (Kelly/proportional)")
    print("  - Minimum drawdown: fixed small notional ($10-$25)")
    print("  - Best overall (Calmar = return/drawdown): balances growth and safety")
    print()
    print("  KEY INSIGHT: Fixed notional has higher SHARPE because it doesn't")
    print("  compound losses. Kelly/proportional have higher TOTAL PNL because")
    print("  they compound gains. The tradeoff is volatility.")
    print("=" * 110)


if __name__ == "__main__":
    main()
