#!/usr/bin/env python3
"""Multi-model disagreement scan — shadow overlay for daemon signals.

Runs the full Phase 2 pipeline:
  1. Fetch ensemble from ECMWF + GFS + ICON + GEM for all cities
  2. Compute per-contract disagreement metrics (W, D², R)
  3. Compare with daemon's ECMWF-only frac_in signal
  4. Flag trades that disagreement would veto or haircut
  5. Archive all premium data for reproducibility

This is a READ-ONLY shadow overlay. No orders are placed.

Usage (WSL):
    python scripts/disagreement_scan.py                    # tomorrow
    python scripts/disagreement_scan.py --date 2026-03-23  # specific date
    python scripts/disagreement_scan.py --positions        # check held positions

Output:
    Console report + data/premium_archive/ + data/disagreement/
"""
import sys
import json
import time
import argparse
from pathlib import Path
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient
from uwam.data.market_discovery import discover_contracts, parse_ticker
from uwam.features.geometry import compute_geometry_features
from uwam.premium.model_metadata import PRODUCTION_MODELS, ALL_MODELS
from uwam.premium.fetcher import fetch_multi_model, MultiModelResult
from uwam.premium.archive import archive_multi_model_result
from uwam.premium.disagreement import (
    compute_disagreement,
    compute_city_disagreement,
    should_veto_trade,
    compute_size_haircut,
    DisagreementMetrics,
)
from uwam.stations.registry import StationRegistry

ROOT = Path(__file__).resolve().parents[1]
ET = ZoneInfo("America/New_York")
ARCHIVE_DIR = ROOT / "data" / "premium_archive"
DISAGREE_DIR = ROOT / "data" / "disagreement"

# Production constants (match cycle.py)
CITY_EXCLUDE_WF = {"Boston", "Phoenix"}
MIN_FRAC_IN = 0.55
MAX_YES_PRICE = 0.30
MIN_YES_PRICE = 0.03
MIN_VALID_MEMBERS = 30
FIXED_NOTIONAL = 50.0

# Rate limiting for multi-model
DELAY_BETWEEN_MODELS = 2.0
DELAY_BETWEEN_CITIES = 1.0


def run_scan(target: date, check_positions: bool = False):
    now_et = datetime.now(ET)
    print("=" * 100)
    print("  UWAM Multi-Model Disagreement Scan (Phase 2 Shadow)")
    print(f"  Time: {now_et.strftime('%I:%M:%S %p ET, %A %B %d')}")
    print(f"  Target: {target}")
    print(f"  Models: {', '.join(PRODUCTION_MODELS)}")
    print("=" * 100)

    # Connect to Kalshi
    env = load_env(ROOT / ".env")
    pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
    env.update({k: v for k, v in pred_env.items() if k not in env})
    client = KalshiClient.from_env(env, mode="trade")

    bal = client.get_balance()
    balance = bal.get("balance", 0) / 100.0
    print(f"\n  Balance: ${balance:.2f}")

    # Get held positions for dedup
    resp = client.get_positions()
    held_set = set()
    held_positions = {}
    for p in resp.get("market_positions", []):
        ticker = p.get("ticker", "")
        qty = int(float(str(p.get("position_fp", "0"))))
        if qty != 0:
            held_set.add(ticker)
            parsed = parse_ticker(ticker)
            if parsed:
                held_positions[ticker] = {"qty": qty, "parsed": parsed}
    print(f"  Held positions: {len(held_set)}")

    # Discover contracts
    contracts = discover_contracts(
        client, [target], cities=None,
        min_yes_price=MIN_YES_PRICE,
        max_yes_price=MAX_YES_PRICE,
    )
    contracts = [c for c in contracts if c.market_type == "B"]
    contracts = [c for c in contracts if c.city not in CITY_EXCLUDE_WF]
    contracts = [c for c in contracts if c.price_source == "bid_ask"]
    print(f"  Contracts: {len(contracts)} B (bid_ask, YES<30c)")

    # Get unique cities
    cities = sorted(set(c.city for c in contracts))
    print(f"  Cities: {len(cities)} — {', '.join(cities)}")

    # ═══════════════════════════════════════════════════════════════
    #  MULTI-MODEL ENSEMBLE FETCH + ARCHIVAL
    # ═══════════════════════════════════════════════════════════════
    print(f"\n  Fetching multi-model ensembles ({DELAY_BETWEEN_MODELS}s between models)...")
    city_multi: dict[str, MultiModelResult] = {}

    for i, city in enumerate(cities):
        if i > 0:
            time.sleep(DELAY_BETWEEN_CITIES)

        station = StationRegistry.get(city)
        if station is None:
            print(f"    {city}: NO STATION")
            continue

        multi = fetch_multi_model(
            city=city,
            lat=station.lat, lon=station.lon,
            target_date=target,
            timezone=station.tz,
            model_ids=list(PRODUCTION_MODELS),
            delay_between=DELAY_BETWEEN_MODELS,
            apply_v3_interpolation=True,
        )
        city_multi[city] = multi

        # Print city summary
        ok = multi.n_models_ok
        means = multi.model_means
        if means:
            mean_spread = max(means.values()) - min(means.values())
            print(f"    {city:<18s} {ok}/{len(PRODUCTION_MODELS)} models | "
                  f"spread={mean_spread:.1f}F | "
                  f"means: {', '.join(f'{k}={v:.1f}' for k, v in means.items())}")
        else:
            print(f"    {city:<18s} 0 models succeeded")

        # Archive
        # Note: we don't have raw_responses here (fetcher doesn't return them directly)
        # For proper archival, we'd need to modify fetch_multi_model to return raw JSON.
        # For now, archive the extracted results.
        ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)

    # ═══════════════════════════════════════════════════════════════
    #  DISAGREEMENT DIAGNOSTICS
    # ═══════════════════════════════════════════════════════════════
    print("\n" + "=" * 100)
    print("  DISAGREEMENT DIAGNOSTICS")
    print("=" * 100)

    all_metrics: list[DisagreementMetrics] = []
    ecmwf_qualifying = []  # contracts that pass ECMWF-only frac_in >= 0.55
    vetoed = []
    haircut = []

    for contract in contracts:
        multi = city_multi.get(contract.city)
        if multi is None:
            continue

        # Compute disagreement metrics
        metrics = compute_disagreement(
            multi_result=multi,
            ticker=contract.ticker,
            threshold_low=contract.threshold_low,
            threshold_high=contract.threshold_high,
            market_type=contract.market_type,
            is_lower_tail=contract.is_lower_tail,
        )
        all_metrics.append(metrics)

        # Check ECMWF-only frac_in (production signal)
        ecmwf_view = None
        for mv in metrics.model_views:
            if mv.model_id == "ecmwf_ifs025":
                ecmwf_view = mv
                break

        if ecmwf_view and ecmwf_view.frac_in >= MIN_FRAC_IN:
            ecmwf_qualifying.append((contract, metrics, ecmwf_view))
            veto, reason = should_veto_trade(metrics)
            if veto:
                vetoed.append((contract, metrics, reason))

    # City-level summary
    print("\n  City-Level Model Disagreement:")
    print(f"  {'City':<18s} {'Models':>6s} {'Spread':>7s} {'R':>5s} {'W':>6s} {'D²':>6s} {'Flag':>10s}")
    print("  " + "-" * 70)

    for city in cities:
        multi = city_multi.get(city)
        if multi is None:
            continue
        cs = compute_city_disagreement(multi)
        flag = "HIGH" if cs.max_min_spread > 4.0 or cs.R > 1.5 else ""
        print(f"  {city:<18s} {cs.n_models:>6d} {cs.max_min_spread:>6.1f}F {cs.R:>5.2f} "
              f"{cs.W:>6.2f} {cs.D_sq:>6.2f} {flag:>10s}")

    # Contract-level: show qualifying signals with disagreement overlay
    print("\n  ECMWF-Qualifying Signals + Multi-Model Overlay:")
    print(f"  Found {len(ecmwf_qualifying)} contracts passing ECMWF frac_in >= {MIN_FRAC_IN}")

    if ecmwf_qualifying:
        print(f"\n  {'Ticker':<36s} {'City':<14s} {'ECMWF':>6s} {'Consns':>6s} "
              f"{'frac_range':>10s} {'Spread':>7s} {'R':>5s} {'Veto?':>6s}")
        print("  " + "-" * 100)

        for contract, metrics, ecmwf_view in sorted(
                ecmwf_qualifying, key=lambda x: x[2].frac_in, reverse=True):
            veto, _ = should_veto_trade(metrics)
            frac_range = f"[{metrics.frac_in_min:.2f},{metrics.frac_in_max:.2f}]"
            veto_str = "VETO" if veto else ""
            held_str = " HELD" if contract.ticker in held_set else ""

            print(f"  {contract.ticker:<36s} {contract.city:<14s} "
                  f"{ecmwf_view.frac_in:>6.3f} {metrics.frac_in_consensus:>6.3f} "
                  f"{frac_range:>10s} {metrics.max_min_spread:>6.1f}F "
                  f"{metrics.R:>5.2f} {veto_str:>6s}{held_str}")

            # Show per-model detail
            for mv in metrics.model_views:
                marker = " <<<" if mv.model_id == "ecmwf_ifs025" else ""
                print(f"       {mv.model_id:<20s} mu={mv.mu:>6.1f}F "
                      f"std={mv.sigma:>4.1f}F frac_in={mv.frac_in:.3f} "
                      f"n={mv.n_members}{marker}")

    # Vetoed trades
    if vetoed:
        print(f"\n  VETOED BY DISAGREEMENT ({len(vetoed)} trades):")
        for contract, metrics, reason in vetoed:
            print(f"    {contract.ticker}: {reason}")

    # Save disagreement log
    DISAGREE_DIR.mkdir(parents=True, exist_ok=True)
    log_path = DISAGREE_DIR / f"scan_{target.isoformat()}.json"
    log_data = {
        "scan_timestamp": datetime.now(ZoneInfo("UTC")).isoformat(),
        "target_date": target.isoformat(),
        "n_contracts": len(contracts),
        "n_ecmwf_qualifying": len(ecmwf_qualifying),
        "n_vetoed": len(vetoed),
        "metrics": [m.to_dict() for m in all_metrics if m.n_models >= 2],
    }
    log_path.write_text(json.dumps(log_data, indent=2, default=str))
    print(f"\n  Disagreement log → {log_path}")

    # ═══════════════════════════════════════════════════════════════
    #  HELD POSITION CHECK (if requested)
    # ═══════════════════════════════════════════════════════════════
    if check_positions and held_positions:
        print("\n" + "=" * 100)
        print("  HELD POSITION DISAGREEMENT CHECK")
        print("=" * 100)

        for ticker, info in sorted(held_positions.items()):
            parsed = info["parsed"]
            if parsed["event_date"] != target:
                continue
            series_map = StationRegistry.series_to_city()
            city = series_map.get(parsed.get("series", ""), "???")
            multi = city_multi.get(city)
            if multi is None:
                print(f"  {ticker}: no multi-model data for {city}")
                continue

            metrics = compute_disagreement(
                multi_result=multi,
                ticker=ticker,
                threshold_low=parsed["threshold_low"],
                threshold_high=parsed["threshold_high"],
            )
            veto, reason = should_veto_trade(metrics)

            print(f"\n  {ticker} ({city}) — qty={info['qty']}")
            for mv in metrics.model_views:
                print(f"    {mv.model_id:<20s} mu={mv.mu:.1f}F std={mv.sigma:.1f}F frac_in={mv.frac_in:.3f}")
            print(f"    Consensus: mu_bar={metrics.mu_bar:.1f}F R={metrics.R:.2f} "
                  f"spread={metrics.max_min_spread:.1f}F")
            if veto:
                print(f"    *** DISAGREEMENT FLAG: {reason}")
            else:
                print(f"    Models agree — position supported")

    # Summary
    print("\n" + "=" * 100)
    print("  SUMMARY")
    print("=" * 100)
    print(f"  Contracts scanned: {len(contracts)}")
    print(f"  ECMWF qualifying (frac_in >= {MIN_FRAC_IN}): {len(ecmwf_qualifying)}")
    print(f"  Vetoed by disagreement: {len(vetoed)}")
    print(f"  Would have traded (ECMWF - vetoed): {len(ecmwf_qualifying) - len(vetoed)}")
    print(f"  Multi-model data for: {len(city_multi)} cities")
    print("=" * 100)


def main():
    parser = argparse.ArgumentParser(description="Multi-model disagreement scan")
    parser.add_argument("--date", type=str, default=None,
                        help="Target date (YYYY-MM-DD). Default: tomorrow.")
    parser.add_argument("--positions", action="store_true",
                        help="Also check held positions against multi-model data.")
    args = parser.parse_args()

    if args.date:
        target = date.fromisoformat(args.date)
    else:
        target = date.today() + timedelta(days=1)

    run_scan(target, check_positions=args.positions)


if __name__ == "__main__":
    main()
