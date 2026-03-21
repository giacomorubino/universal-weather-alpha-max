#!/usr/bin/env python3
"""Calibrated EV-based strict replay — NO, YES, and mixed sides.

Uses the Phase B calibrator artifact to compute calibrated P(YES) from
frac_in, then computes net EV per contract for each side under strict
execution assumptions. Trades only when EV exceeds a minimum threshold.

Modes:
  --side no     (default) Daemon-like NO replay with calibrated fair values
  --side yes    Research: buy cheap YES where ensemble underestimates
  --side mixed  Research: trade whichever side has better EV per contract

Walk-forward + 4 execution sensitivity modes (optimistic/base/strict/conservative).

Usage:
    # Fit calibrator first, then replay:
    python scripts/calibrated_replay.py --side no
    python scripts/calibrated_replay.py --side yes
    python scripts/calibrated_replay.py --side mixed
    python scripts/calibrated_replay.py --side no --slippage strict

    # With custom calibrator path:
    python scripts/calibrated_replay.py --calibrator-dir data/calibration/global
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
    no_pnl_per_contract, yes_pnl_per_contract, round_half_up,
)
from uwam.calibration.calibrator import (
    DecreasingIsotonicCalibrator,
    BucketConditionedCalibrator,
)

ROOT = Path(__file__).resolve().parents[1]

# ── Data paths ──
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

# ── Constants ──
FEE_RATE = 0.07
MIN_VALID_MEMBERS = 30
MIN_TRADES_LIQUIDITY = 2
MIN_EV_PER_CONTRACT = 0.02  # $0.02 minimum net EV to trade

# ── YES-side filter (research, conservative) ──
YES_MAX_FRAC_IN = 0.10      # only when ensemble barely covers bracket
YES_MAX_PRICE = 0.15         # cheapest YES contracts

# ── Slippage modes ──
SLIPPAGE_MODES = {
    "optimistic":    0.000,   # midpoint fill
    "base":          0.005,   # ask-side (+0.5c)
    "strict":        0.015,   # ask + 1c slippage
    "conservative":  0.025,   # ask + 2c slippage
}


@dataclass
class CalibratedTrade:
    """One trade with calibrated EV attribution."""
    event_date: date
    ticker: str
    city: str
    side: str             # "no" or "yes"
    frac_in: float
    p_yes_calibrated: float
    yes_price: float
    fill_price: float     # actual execution price for the chosen side
    settlement: float
    n_contracts: int
    fee: float
    ev_net: float         # net EV per contract at entry
    pnl: float
    slippage_mode: str


@dataclass
class CalibratedReplayResult:
    """Complete calibrated replay results."""
    label: str
    side: str
    trades: list[CalibratedTrade] = field(default_factory=list)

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
    def mean_ev_net(self) -> float:
        return float(np.mean([t.ev_net for t in self.trades])) if self.trades else 0.0

    def sharpe_trading_days(self) -> float:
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


def load_data() -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Load ensemble and market data (same as daemon_backtest)."""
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


def score_all_contracts(
    ensemble: dict[str, pd.DataFrame],
    markets: pd.DataFrame,
    max_yes_price: float = 0.90,
) -> pd.DataFrame:
    """Score all B-contracts up to max_yes_price (side-neutral)."""
    member_cols = [f"member_{i}" for i in range(51)]
    m = markets[
        (markets["market_type"] == "B")
        & (markets["snapshot_yes_price"] >= 0.03)
        & (markets["snapshot_yes_price"] <= max_yes_price)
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

        rows.append({
            "event_date": d,
            "ticker": row["ticker"],
            "city": city,
            "frac_in": features.frac_in,
            "yes_price": row["snapshot_yes_price"],
            "no_price": 1.0 - row["snapshot_yes_price"],
            "settlement": row["settlement"],
            "threshold_low": row["threshold_low"],
            "threshold_high": row["threshold_high"],
        })

    return pd.DataFrame(rows)


def _compute_ev_no(
    p_yes: float, no_fill_price: float, yes_price: float, n: int,
) -> float:
    """Net EV per contract for buying NO."""
    p_no = 1.0 - p_yes
    fee = kalshi_entry_fee(n, int(round(yes_price * 100)), FEE_RATE) / n
    return p_no - no_fill_price - fee


def _compute_ev_yes(
    p_yes: float, yes_fill_price: float, yes_price: float, n: int,
) -> float:
    """Net EV per contract for buying YES."""
    fee = kalshi_entry_fee(n, int(round(yes_price * 100)), FEE_RATE) / n
    return p_yes - yes_fill_price - fee


def run_calibrated_replay(
    scored: pd.DataFrame,
    calibrator: DecreasingIsotonicCalibrator | BucketConditionedCalibrator,
    side: str = "no",
    slippage_adder: float = 0.005,
    slippage_mode_name: str = "base",
    fixed_notional: float = 25.0,
    label: str = "",
) -> CalibratedReplayResult:
    """Run EV-based calibrated replay.

    For each contract:
      1. Get calibrated p_yes from calibrator
      2. Compute net EV for the requested side
      3. Trade only if EV_net > MIN_EV_PER_CONTRACT
      4. Compute PnL

    Args:
        scored: DataFrame from score_all_contracts()
        calibrator: fitted calibrator
        side: "no", "yes", or "mixed"
        slippage_adder: added to midpoint to get fill price
        slippage_mode_name: label for the slippage mode
        fixed_notional: dollars per trade
        label: human-readable label
    """
    result = CalibratedReplayResult(label=label, side=side)

    for _, row in scored.iterrows():
        frac_in = row["frac_in"]
        yes_price = row["yes_price"]
        no_mid = row["no_price"]

        # Get calibrated P(YES)
        if isinstance(calibrator, BucketConditionedCalibrator):
            p_yes = calibrator.predict_scalar(frac_in, yes_price)
        else:
            p_yes = calibrator.predict_scalar(frac_in)

        # Fill prices
        no_fill = min(no_mid + slippage_adder, 0.99)
        yes_fill = min(yes_price + slippage_adder, 0.99)

        if no_fill <= 0.01 or yes_fill <= 0.01:
            continue

        # Sizing (fixed notional)
        n_no = max(0, int(fixed_notional / no_fill))
        n_yes = max(0, int(fixed_notional / yes_fill))

        # Compute EVs
        ev_no = _compute_ev_no(p_yes, no_fill, yes_price, max(n_no, 1))
        ev_yes = _compute_ev_yes(p_yes, yes_fill, yes_price, max(n_yes, 1))

        # Select side and filter
        if side == "no":
            if ev_no < MIN_EV_PER_CONTRACT:
                continue
            trade_side = "no"
            fill_price = no_fill
            ev_net = ev_no
            n_contracts = n_no
        elif side == "yes":
            # YES filter: only cheap contracts where ensemble barely covers
            if frac_in > YES_MAX_FRAC_IN or yes_price > YES_MAX_PRICE:
                continue
            if ev_yes < MIN_EV_PER_CONTRACT:
                continue
            trade_side = "yes"
            fill_price = yes_fill
            ev_net = ev_yes
            n_contracts = n_yes
        else:  # mixed
            if ev_no >= ev_yes and ev_no >= MIN_EV_PER_CONTRACT:
                trade_side = "no"
                fill_price = no_fill
                ev_net = ev_no
                n_contracts = n_no
            elif ev_yes > ev_no and ev_yes >= MIN_EV_PER_CONTRACT:
                trade_side = "yes"
                fill_price = yes_fill
                ev_net = ev_yes
                n_contracts = n_yes
            else:
                continue  # neither side has sufficient EV

        if n_contracts <= 0:
            continue

        # Fee
        yes_cents = int(round(yes_price * 100))
        fee = kalshi_entry_fee(n_contracts, yes_cents, FEE_RATE)

        # PnL
        fee_per = fee / n_contracts
        settlement_yes = row["settlement"] == 1.0

        if trade_side == "no":
            pnl_per = no_pnl_per_contract(settlement_yes, fill_price, fee_per)
        else:
            pnl_per = yes_pnl_per_contract(settlement_yes, fill_price, fee_per)
        pnl = pnl_per * n_contracts

        result.trades.append(CalibratedTrade(
            event_date=row["event_date"],
            ticker=row["ticker"],
            city=row["city"],
            side=trade_side,
            frac_in=frac_in,
            p_yes_calibrated=p_yes,
            yes_price=yes_price,
            fill_price=fill_price,
            settlement=row["settlement"],
            n_contracts=n_contracts,
            fee=fee,
            ev_net=ev_net,
            pnl=pnl,
            slippage_mode=slippage_mode_name,
        ))

    return result


def print_result(r: CalibratedReplayResult, indent: str = "  ") -> None:
    print(f"{indent}Side: {r.side} | Trades: {r.n_trades} | Wins: {r.n_wins} | "
          f"Hit: {r.hit_rate:.1%} | PnL: ${r.total_pnl:,.2f}")
    print(f"{indent}EV/trade: ${r.ev_per_trade:.4f} | Mean EV_net: ${r.mean_ev_net:.4f} | "
          f"Sharpe: {r.sharpe_trading_days():.3f}")


def main():
    parser = argparse.ArgumentParser(
        description="Calibrated EV-based strict replay")
    parser.add_argument("--side", choices=["no", "yes", "mixed"], default="no")
    parser.add_argument("--slippage", choices=list(SLIPPAGE_MODES.keys()), default=None,
                        help="Run single slippage mode (default: run all 4)")
    parser.add_argument("--calibrator-dir", type=str, default=None,
                        help="Path to fitted calibrator directory")
    parser.add_argument("--bankroll", type=float, default=708.0)
    parser.add_argument("--notional", type=float, default=25.0)
    parser.add_argument("--fit-inline", action="store_true",
                        help="Fit calibrator inline (if no saved artifact)")
    args = parser.parse_args()

    print("=" * 70)
    print(f"  CALIBRATED EV-BASED REPLAY — SIDE: {args.side.upper()}")
    print(f"  Min EV threshold: ${MIN_EV_PER_CONTRACT:.2f}/contract")
    print("=" * 70)

    # Load data
    print("\n[1] Loading data...")
    ensemble, markets = load_data()
    print(f"    {len(ensemble)} cities, {len(markets)} settled markets")

    # Score all contracts (side-neutral, wider universe for YES research)
    max_yes = 0.90 if args.side in ("yes", "mixed") else 0.30
    print(f"\n[2] Scoring B contracts (YES <= ${max_yes:.0%})...")
    scored = score_all_contracts(ensemble, markets, max_yes_price=max_yes)
    print(f"    {len(scored)} scored contracts across "
          f"{scored['event_date'].nunique()} dates")

    # Load or fit calibrator
    print("\n[3] Loading calibrator...")
    if args.calibrator_dir:
        cal_path = Path(args.calibrator_dir)
    else:
        cal_path = ROOT / "data" / "calibration" / "global"

    calibrator: DecreasingIsotonicCalibrator | BucketConditionedCalibrator

    if cal_path.exists() and (cal_path / "calibrator.pkl").exists():
        calibrator = DecreasingIsotonicCalibrator.load(cal_path)
        print(f"    Loaded from {cal_path}")
    elif args.fit_inline or not cal_path.exists():
        print("    No saved calibrator found. Fitting inline...")
        # Need daemon universe for calibrator training
        daemon_scored = score_all_contracts(ensemble, markets, max_yes_price=0.30)
        calibrator = DecreasingIsotonicCalibrator()
        frac_arr = daemon_scored["frac_in"].values
        settle_arr = daemon_scored["settlement"].values
        date_arr = daemon_scored["event_date"].values
        cal_result = calibrator.fit(frac_arr, settle_arr, date_arr)
        print(f"    Fitted: n={cal_result.n_training_samples}, "
              f"global_yes_rate={cal_result.global_yes_rate:.3f}, "
              f"OOS error={cal_result.mean_oos_cal_error_pp:.1f}pp")
        # Save for future use
        cal_path.mkdir(parents=True, exist_ok=True)
        calibrator.save(cal_path)
        print(f"    Saved to {cal_path}")
    else:
        print(f"    ERROR: Calibrator not found at {cal_path}")
        print(f"    Run with --fit-inline to fit from data.")
        sys.exit(1)

    # Run replay
    if args.slippage:
        modes = {args.slippage: SLIPPAGE_MODES[args.slippage]}
    else:
        modes = SLIPPAGE_MODES

    print(f"\n[4] Running calibrated replay ({len(modes)} slippage mode(s))...")

    # Also run daemon baseline (NO side only) for comparison
    if args.side == "no":
        print("\n  --- Daemon baseline (frac_in >= 0.50, YES < 30c, NO only) ---")
        sys.path.insert(0, str(ROOT / "scripts"))
        from daemon_backtest import run_daemon_replay, score_all_dates
        daemon_scored_df = score_all_dates(ensemble, markets)
        daemon_base = run_daemon_replay(
            daemon_scored_df, bankroll=args.bankroll, slippage_adder=0.005,
            label="daemon_baseline"
        )
        print(f"  Daemon: {daemon_base.n_trades} trades | "
              f"Hit: {daemon_base.hit_rate:.1%} | "
              f"PnL: ${daemon_base.total_pnl:,.2f} | "
              f"Sharpe: {daemon_base.sharpe_trading_days():.3f}")

    print(f"\n  --- Calibrated {args.side.upper()} replay ---")
    print(f"  {'Mode':<14s} {'Slip':>6s} {'N':>6s} {'Hit%':>6s} {'EV/trade':>10s} "
          f"{'MeanEV_net':>10s} {'PnL':>10s} {'Sharpe':>7s}")
    print(f"  {'-' * 72}")

    all_results = {}
    for mode, slip in modes.items():
        r = run_calibrated_replay(
            scored, calibrator, side=args.side,
            slippage_adder=slip, slippage_mode_name=mode,
            fixed_notional=args.notional, label=f"calibrated_{args.side}_{mode}",
        )
        all_results[mode] = r
        print(f"  {mode:<14s} {slip*100:>5.1f}c {r.n_trades:>6d} "
              f"{r.hit_rate:>5.1%} ${r.ev_per_trade:>9.4f} "
              f"${r.mean_ev_net:>9.4f} ${r.total_pnl:>9.2f} "
              f"{r.sharpe_trading_days():>7.3f}")

    # Walk-forward analysis (base slippage, 70/30 split)
    all_dates = sorted(scored["event_date"].unique())
    n_total = len(all_dates)
    if n_total > 10:
        split_idx = int(n_total * 0.70)
        split_date = all_dates[split_idx]
        train_scored = scored[scored["event_date"] <= split_date]
        test_scored = scored[scored["event_date"] > split_date]

        print(f"\n  --- Walk-forward 70/30 split at {split_date} ---")

        # Fit calibrator on train only
        wf_cal = DecreasingIsotonicCalibrator()
        train_frac = train_scored["frac_in"].values
        train_settle = train_scored["settlement"].values
        train_dates = train_scored["event_date"].values
        wf_cal.fit(train_frac, train_settle, train_dates, n_bootstrap=0)

        r_train = run_calibrated_replay(
            train_scored, wf_cal, side=args.side,
            slippage_adder=0.005, slippage_mode_name="base",
            fixed_notional=args.notional, label="wf_train",
        )
        r_test = run_calibrated_replay(
            test_scored, wf_cal, side=args.side,
            slippage_adder=0.005, slippage_mode_name="base",
            fixed_notional=args.notional, label="wf_test",
        )

        print(f"  {'Period':<14s} {'N':>6s} {'Hit%':>6s} {'EV/trade':>10s} "
              f"{'PnL':>10s} {'Sharpe':>7s}")
        print(f"  {'-' * 55}")
        for name, r in [("TRAIN (IS)", r_train), ("TEST (OOS)", r_test)]:
            print(f"  {name:<14s} {r.n_trades:>6d} {r.hit_rate:>5.1%} "
                  f"${r.ev_per_trade:>9.4f} ${r.total_pnl:>9.2f} "
                  f"{r.sharpe_trading_days():>7.3f}")

        if r_train.n_trades > 0 and r_test.n_trades > 0:
            sharpe_decay = 1.0 - r_test.sharpe_trading_days() / r_train.sharpe_trading_days() \
                if r_train.sharpe_trading_days() != 0 else float("inf")
            print(f"\n  Sharpe decay: {sharpe_decay:+.1%}")

    # City breakdown (base slippage)
    base_result = all_results.get("base") or list(all_results.values())[0]
    if base_result.n_trades > 0:
        print(f"\n  City breakdown (base slippage):")
        print(f"  {'City':<16s} {'N':>5s} {'Hit%':>6s} {'PnL':>10s}")
        print(f"  {'-' * 40}")
        for city, d in list(base_result.city_breakdown().items())[:10]:
            print(f"  {city:<16s} {d['n']:>5d} {d['hit']:>5.1%} ${d['pnl']:>9.2f}")

    # Save results
    out_dir = ROOT / "data" / "calibrated_replay"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"calibrated_{args.side}_results.json"

    summary = {
        "side": args.side,
        "min_ev_threshold": MIN_EV_PER_CONTRACT,
        "notional": args.notional,
        "n_dates": n_total,
        "modes": {
            mode: {
                "slippage_cents": round(SLIPPAGE_MODES[mode] * 100, 1),
                "n_trades": r.n_trades,
                "hit_rate": round(r.hit_rate, 4),
                "ev_per_trade": round(r.ev_per_trade, 6),
                "mean_ev_net": round(r.mean_ev_net, 6),
                "total_pnl": round(r.total_pnl, 2),
                "sharpe": round(r.sharpe_trading_days(), 4),
            }
            for mode, r in all_results.items()
        },
    }

    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\n  Results saved to {out_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
