#!/usr/bin/env python3
"""Live EV-ranked mispricing scanner using calibrated probabilities.

For every live contract:
  1. Fetch ensemble, compute frac_in
  2. Look up P(YES) from calibrator
  3. Get executable prices from orderbook (YES ask, NO ask — not midpoint)
  4. Compute net EV per contract for each side
  5. Rank by net EV (biggest first)
  6. Flag side (YES or NO) and confidence level

Usage:
    python scripts/scan_mispricings.py
    python scripts/scan_mispricings.py --min-ev 0.03 --top 20
    python scripts/scan_mispricings.py --calibrator-dir data/calibration/global
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from uwam.config.env import load_env
from uwam.contracts.semantics import kalshi_entry_fee
from uwam.data.kalshi_client import KalshiClient
from uwam.data.market_discovery import discover_contracts
from uwam.features.geometry import compute_geometry_features
from uwam.forecasts.tmax_extractor import extract_member_tmax_v3
from uwam.stations.registry import StationRegistry
from uwam.calibration.calibrator import DecreasingIsotonicCalibrator

ROOT = Path(__file__).resolve().parents[1]

FEE_RATE = 0.07
ENSEMBLE_TIMEOUT = 15.0
MIN_VALID_MEMBERS = 30
DEFAULT_SLIPPAGE = 0.005  # 0.5c slippage proxy


def _compute_ev(p_yes: float, fill_price: float, yes_price_cents: int,
                n: int, side: str) -> float:
    """Net EV per contract for a given side."""
    fee = kalshi_entry_fee(max(n, 1), yes_price_cents, FEE_RATE) / max(n, 1)
    if side == "no":
        return (1.0 - p_yes) - fill_price - fee
    else:
        return p_yes - fill_price - fee


def main():
    parser = argparse.ArgumentParser(description="Live EV-ranked mispricing scanner")
    parser.add_argument("--min-ev", type=float, default=0.02,
                        help="Minimum net EV per contract to display (default: $0.02)")
    parser.add_argument("--top", type=int, default=15,
                        help="Number of top mispricings to show")
    parser.add_argument("--calibrator-dir", type=str, default=None)
    parser.add_argument("--fit-inline", action="store_true",
                        help="Fit calibrator from backtest data if not saved")
    parser.add_argument("--max-yes-price", type=float, default=0.90,
                        help="Max YES price to scan (default: 0.90)")
    args = parser.parse_args()

    # Load API keys
    env: dict[str, str] = {}
    for p in [ROOT / ".env",
              Path("/mnt/c/Users/giaco/projects/predmarket/.env"),
              Path("C:/Users/giaco/projects/predmarket/.env")]:
        if p.exists():
            env.update(load_env(p))

    client = KalshiClient.from_env(env, mode="read")

    # Load calibrator
    if args.calibrator_dir:
        cal_path = Path(args.calibrator_dir)
    else:
        cal_path = ROOT / "data" / "calibration" / "global"

    if cal_path.exists() and (cal_path / "calibrator.pkl").exists():
        calibrator = DecreasingIsotonicCalibrator.load(cal_path)
        print(f"Loaded calibrator from {cal_path}")
    elif args.fit_inline:
        print("Fitting calibrator inline from backtest data...")
        # Import backtest data loader
        sys.path.insert(0, str(ROOT / "scripts"))
        from daemon_backtest import load_data, score_all_dates
        ensemble, markets = load_data()
        scored = score_all_dates(ensemble, markets)
        calibrator = DecreasingIsotonicCalibrator()
        calibrator.fit(
            scored["frac_in"].values,
            scored["settlement"].values,
            scored["event_date"].values,
        )
        cal_path.mkdir(parents=True, exist_ok=True)
        calibrator.save(cal_path)
        print(f"Fitted and saved to {cal_path}")
    else:
        print(f"No calibrator at {cal_path}. Use --fit-inline or --calibrator-dir.")
        sys.exit(1)

    # Discover contracts
    tomorrow = date.today() + timedelta(days=1)
    print(f"\nScanning contracts for {tomorrow}...")

    contracts = discover_contracts(
        client, [tomorrow], cities=None,
        min_yes_price=0.03, max_yes_price=args.max_yes_price,
    )
    contracts = [c for c in contracts if c.market_type == "B"]
    contracts = [c for c in contracts if c.price_source == "bid_ask"]
    print(f"Found {len(contracts)} B contracts with bid_ask quotes")

    if not contracts:
        print("No contracts found.")
        return

    # Fetch ensemble per city
    city_members: dict[str, np.ndarray] = {}
    cities_in_contracts = set(c.city for c in contracts)

    for city in cities_in_contracts:
        if city in city_members:
            continue
        station = StationRegistry.get(city)
        if station is None:
            city_members[city] = np.array([])
            continue
        try:
            members = extract_member_tmax_v3(
                lat=station.lat, lon=station.lon,
                target_date=tomorrow, timezone=station.tz,
                timeout=ENSEMBLE_TIMEOUT,
            )
        except Exception as e:
            print(f"  Ensemble fetch failed for {city}: {e}")
            city_members[city] = np.array([])
            continue

        if members is None:
            city_members[city] = np.array([])
        else:
            city_members[city] = members

    # Score and compute EV
    opportunities = []

    for c in contracts:
        members = city_members.get(c.city, np.array([]))
        valid = members[np.isfinite(members)] if len(members) > 0 else members
        if len(valid) < MIN_VALID_MEMBERS:
            continue

        features = compute_geometry_features(
            members, c.threshold_low, c.threshold_high,
            c.market_type, c.is_lower_tail,
        )
        if features is None:
            continue

        p_yes = calibrator.predict_scalar(features.frac_in)
        p_no = 1.0 - p_yes
        yes_cents = int(round(c.yes_price * 100))

        # Executable prices (ask-side with slippage)
        no_fill = min(c.no_price + DEFAULT_SLIPPAGE, 0.99)
        yes_fill = min(c.yes_price + DEFAULT_SLIPPAGE, 0.99)

        # EV for 1 contract
        ev_no = _compute_ev(p_yes, no_fill, yes_cents, 1, "no")
        ev_yes = _compute_ev(p_yes, yes_fill, yes_cents, 1, "yes")

        # Pick best side
        if ev_no >= ev_yes and ev_no >= args.min_ev:
            best_side = "NO"
            best_ev = ev_no
        elif ev_yes > ev_no and ev_yes >= args.min_ev:
            best_side = "YES"
            best_ev = ev_yes
        else:
            continue

        opportunities.append({
            "ticker": c.ticker,
            "city": c.city,
            "midpoint": c.midpoint,
            "frac_in": features.frac_in,
            "ens_mean": features.ens_mean,
            "ens_std": features.ens_std,
            "p_yes": round(p_yes, 4),
            "p_no": round(p_no, 4),
            "yes_price": c.yes_price,
            "no_price": c.no_price,
            "spread_cents": c.spread_cents,
            "best_side": best_side,
            "ev_no": round(ev_no, 4),
            "ev_yes": round(ev_yes, 4),
            "best_ev": round(best_ev, 4),
        })

    # Sort by EV descending
    opportunities.sort(key=lambda x: x["best_ev"], reverse=True)

    # Display
    print(f"\n  Top {min(args.top, len(opportunities))} mispricings "
          f"(EV >= ${args.min_ev:.2f}/contract):")
    print()
    print(f"  {'#':>2s}  {'Ticker':<28s} {'City':<12s} {'Side':>4s} "
          f"{'frac_in':>7s} {'P(YES)':>7s} {'Price':>6s} {'Sprd':>4s} "
          f"{'EV_net':>7s}")
    print(f"  {'-' * 85}")

    for i, opp in enumerate(opportunities[:args.top]):
        price = opp["yes_price"] if opp["best_side"] == "YES" else opp["no_price"]
        spread = f"{opp['spread_cents']}c" if opp["spread_cents"] is not None else " -"
        print(f"  {i+1:>2d}  {opp['ticker']:<28s} {opp['city']:<12s} "
              f"{opp['best_side']:>4s} {opp['frac_in']:>7.3f} "
              f"{opp['p_yes']:>7.3f} ${price:.2f} {spread:>4s} "
              f"${opp['best_ev']:>6.4f}")

    print(f"\n  Total opportunities: {len(opportunities)}")
    if opportunities:
        sides = [o["best_side"] for o in opportunities]
        print(f"  NO: {sides.count('NO')} | YES: {sides.count('YES')}")
        print(f"  Mean EV: ${np.mean([o['best_ev'] for o in opportunities]):.4f}")

    # Save results
    out_dir = ROOT / "data" / "scanner"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"scan_{tomorrow}.json"
    with open(out_path, "w") as f:
        json.dump({
            "date": str(tomorrow),
            "n_scanned": len(contracts),
            "n_opportunities": len(opportunities),
            "min_ev_threshold": args.min_ev,
            "opportunities": opportunities,
        }, f, indent=2)
    print(f"\n  Saved to {out_path}")


if __name__ == "__main__":
    main()
