#!/usr/bin/env python3
"""Model-level mixture pricing scan — Phase 4 shadow.

Runs the full Phase 4 pipeline:
  1. Fetch ensemble from 4 production models for all cities
  2. Compute per-model frac_in for every contract
  3. Form weighted mixture: frac_in_mix = Σ w_k * frac_in_k
  4. Compare mixture vs ECMWF-only signal selection
  5. Show which trades the mixture would add, remove, or resize
  6. Archive all data for walk-forward weight calibration

This is a READ-ONLY shadow overlay. No orders are placed.

Usage (WSL):
    python scripts/mixture_scan.py                       # tomorrow
    python scripts/mixture_scan.py --date 2026-03-23     # specific date
    python scripts/mixture_scan.py --weights skill_prior # use skill priors
"""
import sys
import json
import argparse
from pathlib import Path
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient
from uwam.data.market_discovery import discover_contracts, parse_ticker
from uwam.premium.model_metadata import PRODUCTION_MODELS
from uwam.premium.fetcher import fetch_multi_model
from uwam.premium.disagreement import compute_disagreement, should_veto_trade
from uwam.premium.mixture import (
    compute_mixture_price,
    equal_weights,
    skill_prior_weights,
    MixtureWeights,
    MixturePriceResult,
    MixtureSignal,
)
from uwam.stations.registry import StationRegistry

ROOT = Path(__file__).resolve().parents[1]
ET = ZoneInfo("America/New_York")

# Production constants
CITY_EXCLUDE_WF = {"Boston", "Phoenix"}
MIN_FRAC_IN_ECMWF = 0.55
MIN_FRAC_IN_MIXTURE = 0.45  # mixture threshold is lower (spread-diluted)
MAX_YES_PRICE = 0.30
MIN_YES_PRICE = 0.03
FIXED_NOTIONAL = 50.0
DELAY_BETWEEN_MODELS = 2.0
DELAY_BETWEEN_CITIES = 1.0


def run_scan(target: date, weight_scheme: str = "equal"):
    now_et = datetime.now(ET)
    print("=" * 110)
    print("  UWAM Model-Level Mixture Pricing Scan (Phase 4 Shadow)")
    print(f"  Time: {now_et.strftime('%I:%M:%S %p ET, %A %B %d')}")
    print(f"  Target: {target}")
    print(f"  Weights: {weight_scheme}")
    print("=" * 110)

    # Select weight scheme
    if weight_scheme == "skill_prior":
        weights = skill_prior_weights()
    else:
        weights = equal_weights()

    print(f"  Model weights: {', '.join(f'{k}={v:.2f}' for k, v in weights.weights.items())}")

    # Connect
    env = load_env(ROOT / ".env")
    pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
    env.update({k: v for k, v in pred_env.items() if k not in env})
    client = KalshiClient.from_env(env, mode="read")

    # Discover contracts
    contracts = discover_contracts(
        client, [target], cities=None,
        min_yes_price=MIN_YES_PRICE,
        max_yes_price=MAX_YES_PRICE,
    )
    contracts = [c for c in contracts if c.market_type == "B"]
    contracts = [c for c in contracts if c.city not in CITY_EXCLUDE_WF]
    contracts = [c for c in contracts if c.price_source == "bid_ask"]
    print(f"\n  Contracts: {len(contracts)} B (bid_ask, YES<30c)")

    cities = sorted(set(c.city for c in contracts))
    print(f"  Cities: {len(cities)}")

    # Fetch multi-model ensembles
    import time
    print(f"\n  Fetching 4-model ensembles...")
    city_multi = {}
    for i, city in enumerate(cities):
        if i > 0:
            time.sleep(DELAY_BETWEEN_CITIES)
        station = StationRegistry.get(city)
        if station is None:
            continue
        multi = fetch_multi_model(
            city=city, lat=station.lat, lon=station.lon,
            target_date=target, timezone=station.tz,
            model_ids=list(PRODUCTION_MODELS),
            delay_between=DELAY_BETWEEN_MODELS,
        )
        city_multi[city] = multi
        ok = multi.n_models_ok
        print(f"    {city:<18s} {ok}/4 models")

    # ═══════════════════════════════════════════════════════════
    #  MIXTURE PRICING
    # ═══════════════════════════════════════════════════════════
    print("\n" + "=" * 110)
    print("  MIXTURE PRICING vs ECMWF-ONLY")
    print("=" * 110)

    results: list[tuple[MixturePriceResult, any]] = []
    signals: list[MixtureSignal] = []

    for contract in contracts:
        multi = city_multi.get(contract.city)
        if multi is None:
            continue

        price_result = compute_mixture_price(
            multi_result=multi,
            ticker=contract.ticker,
            threshold_low=contract.threshold_low,
            threshold_high=contract.threshold_high,
            market_type=contract.market_type,
            is_lower_tail=contract.is_lower_tail,
            weights=weights,
            yes_price=contract.yes_price,
            no_price=1.0 - (contract.yes_bid or contract.yes_price),
        )
        results.append((price_result, contract))

        # Disagreement check
        disagree = compute_disagreement(
            multi_result=multi,
            ticker=contract.ticker,
            threshold_low=contract.threshold_low,
            threshold_high=contract.threshold_high,
        )
        veto, _ = should_veto_trade(disagree)

        ecmwf_fi = price_result.ecmwf_frac_in or 0.0
        mix_fi = price_result.frac_in_mixture if np.isfinite(price_result.frac_in_mixture) else 0.0
        spread_fi = price_result.frac_in_spread_weighted if np.isfinite(price_result.frac_in_spread_weighted) else mix_fi

        signal = MixtureSignal(
            ticker=contract.ticker,
            city=contract.city,
            target_date=target.isoformat(),
            threshold_low=contract.threshold_low,
            threshold_high=contract.threshold_high,
            ecmwf_frac_in=ecmwf_fi,
            mixture_frac_in=mix_fi,
            spread_weighted_frac_in=spread_fi,
            frac_in_model_std=price_result.frac_in_model_std if np.isfinite(price_result.frac_in_model_std) else 0.0,
            n_models=price_result.n_models,
            max_min_spread=disagree.max_min_spread if np.isfinite(disagree.max_min_spread) else 0.0,
            R=disagree.R if np.isfinite(disagree.R) else 0.0,
            yes_price=contract.yes_price,
            no_price=1.0 - (contract.yes_bid or contract.yes_price),
            mixture_edge_no=price_result.mixture_edge_no or 0.0,
            passes_ecmwf_threshold=ecmwf_fi >= MIN_FRAC_IN_ECMWF,
            passes_mixture_threshold=mix_fi >= MIN_FRAC_IN_MIXTURE,
            passes_disagreement=not veto,
        )
        signals.append(signal)

    # Sort by mixture frac_in descending
    signals.sort(key=lambda s: s.mixture_frac_in, reverse=True)

    # ── Display: top signals ──
    n_show = min(20, len(signals))
    print(f"\n  Top {n_show} by mixture frac_in:")
    print(f"  {'#':>3s} {'Ticker':<36s} {'City':<14s} {'ECMWF':>6s} {'Mix':>6s} "
          f"{'SprdW':>6s} {'Std':>5s} {'R':>5s} {'YES':>5s} {'Edge':>6s} {'Status':<20s}")
    print("  " + "-" * 120)

    for i, s in enumerate(signals[:n_show]):
        status_parts = []
        if s.passes_ecmwf_threshold:
            status_parts.append("E")
        if s.passes_mixture_threshold:
            status_parts.append("M")
        if s.passes_disagreement:
            status_parts.append("D")
        if s.is_actionable:
            status = "ACTIONABLE (" + "+".join(status_parts) + ")"
        else:
            failed = []
            if not s.passes_ecmwf_threshold:
                failed.append("ecmwf<0.55")
            if not s.passes_mixture_threshold:
                failed.append(f"mix<{MIN_FRAC_IN_MIXTURE}")
            if not s.passes_disagreement:
                failed.append("disagree")
            status = ", ".join(failed)

        print(f"  {i+1:>3d} {s.ticker:<36s} {s.city:<14s} "
              f"{s.ecmwf_frac_in:>6.3f} {s.mixture_frac_in:>6.3f} "
              f"{s.spread_weighted_frac_in:>6.3f} {s.frac_in_model_std:>5.3f} "
              f"{s.R:>5.2f} ${s.yes_price:.2f} {s.mixture_edge_no:>+6.3f} "
              f"{status:<20s}")

    # ── Comparison: ECMWF-only vs Mixture selection ──
    ecmwf_selected = [s for s in signals if s.passes_ecmwf_threshold and s.passes_disagreement]
    mixture_selected = [s for s in signals if s.is_actionable]
    ecmwf_only = [s for s in ecmwf_selected if not s.passes_mixture_threshold]
    mixture_only = [s for s in mixture_selected if not s.passes_ecmwf_threshold]
    both = [s for s in signals if s.passes_ecmwf_threshold and s.passes_mixture_threshold and s.passes_disagreement]

    print(f"\n  SELECTION COMPARISON:")
    print(f"    ECMWF-only (frac_in >= {MIN_FRAC_IN_ECMWF}, no disagree veto): {len(ecmwf_selected)}")
    print(f"    Mixture (frac_in_mix >= {MIN_FRAC_IN_MIXTURE} + ECMWF >= {MIN_FRAC_IN_ECMWF}, no veto): {len(mixture_selected)}")
    print(f"    In both: {len(both)}")
    print(f"    ECMWF passes but mixture would filter: {len(ecmwf_only)}")
    print(f"    Mixture adds (ECMWF < 0.55 but mixture >= 0.45): {len(mixture_only)}")

    if ecmwf_only:
        print(f"\n  ECMWF would trade, mixture would FILTER OUT:")
        for s in ecmwf_only:
            print(f"    {s.ticker:<36s} ecmwf={s.ecmwf_frac_in:.3f} mix={s.mixture_frac_in:.3f} "
                  f"(mixture diluted by wider GFS/ICON/GEM spread)")

    if mixture_only:
        print(f"\n  Mixture would ADD (ECMWF below threshold but consensus strong):")
        for s in mixture_only:
            print(f"    {s.ticker:<36s} ecmwf={s.ecmwf_frac_in:.3f} mix={s.mixture_frac_in:.3f}")

    # ── Per-model frac_in comparison for top signals ──
    print(f"\n  PER-MODEL DETAIL for top signals:")
    for s in signals[:min(10, len(signals))]:
        if s.mixture_frac_in < 0.30:
            continue
        pr = None
        for p, c in results:
            if p.ticker == s.ticker:
                pr = p
                break
        if pr is None:
            continue
        print(f"\n    {s.ticker} ({s.city})")
        for mid in PRODUCTION_MODELS:
            mp = pr.model_probs.get(mid)
            if mp:
                w = pr.weights_used.get(mid, 0.0)
                marker = " <<<" if mid == "ecmwf_ifs025" else ""
                print(f"      {mid:<20s} w={w:.2f} frac_in={mp.frac_in:.3f} "
                      f"mu={mp.ens_mean:.1f}F std={mp.ens_std:.1f}F{marker}")
        print(f"      {'MIXTURE':<20s}        frac_in={s.mixture_frac_in:.3f} "
              f"(spread_w={s.spread_weighted_frac_in:.3f})")

    # Save scan results
    output_dir = ROOT / "data" / "mixture"
    output_dir.mkdir(parents=True, exist_ok=True)
    scan_path = output_dir / f"scan_{target.isoformat()}.json"
    scan_data = {
        "scan_ts": datetime.now(ZoneInfo("UTC")).isoformat(),
        "target_date": target.isoformat(),
        "weight_scheme": weight_scheme,
        "weights": weights.to_dict(),
        "n_contracts": len(contracts),
        "n_ecmwf_selected": len(ecmwf_selected),
        "n_mixture_selected": len(mixture_selected),
        "signals": [s.to_dict() for s in signals if s.mixture_frac_in >= 0.20],
    }
    scan_path.write_text(json.dumps(scan_data, indent=2, default=str))
    print(f"\n  Scan saved → {scan_path}")

    # Summary
    print("\n" + "=" * 110)
    print(f"  SUMMARY")
    print(f"    Contracts: {len(contracts)} | Models: 4 | Weights: {weight_scheme}")
    print(f"    ECMWF-only signals: {len(ecmwf_selected)}")
    print(f"    Mixture signals: {len(mixture_selected)}")
    print(f"    Mixture filters out: {len(ecmwf_only)} | Mixture adds: {len(mixture_only)}")
    print("=" * 110)


def main():
    parser = argparse.ArgumentParser(description="Model-level mixture pricing scan")
    parser.add_argument("--date", type=str, default=None)
    parser.add_argument("--weights", choices=["equal", "skill_prior"], default="equal")
    args = parser.parse_args()

    target = date.fromisoformat(args.date) if args.date else date.today() + timedelta(days=1)
    run_scan(target, weight_scheme=args.weights)


if __name__ == "__main__":
    main()
