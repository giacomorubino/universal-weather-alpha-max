#!/usr/bin/env python3
"""Validate replay fill price assumptions against live orderbook data.

The strict replay engine uses a 0.5c spread proxy (strict_engine.py:214)
to approximate crossing the NO ask. This script captures actual bid-ask
spreads from the Kalshi orderbook during the daemon's trading window for
YES < 30c B contracts and compares against the proxy.

Usage:
    python scripts/validate_spreads.py                # read-only scan
    python scripts/validate_spreads.py --output spreads.json  # save results

Requires: KALSHI_READ_ONLY + KALSHI_PRIVATE_KEY_PATH in .env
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
from uwam.data.kalshi_client import KalshiClient
from uwam.data.market_discovery import discover_contracts

ROOT = Path(__file__).resolve().parents[1]

# Replay assumptions to validate against (from remediated.py / strict_engine.py)
REPLAY_SPREAD_PROXY_CENTS = 0.5  # the 0.5c adder used in _compute_fill_price()


def main():
    parser = argparse.ArgumentParser(
        description="Validate replay spread assumptions vs live orderbook")
    parser.add_argument("--output", type=str, default=None,
                        help="Save results to JSON file")
    args = parser.parse_args()

    # Load API keys
    env_paths = [ROOT / ".env"]
    pred_env = Path("/mnt/c/Users/giaco/projects/predmarket/.env")
    if not pred_env.exists():
        pred_env = Path("C:/Users/giaco/projects/predmarket/.env")
    if pred_env.exists():
        env_paths.append(pred_env)

    env: dict[str, str] = {}
    for p in env_paths:
        if p.exists():
            env.update(load_env(p))

    client = KalshiClient.from_env(env, mode="read")

    # Target: tomorrow's contracts (the daemon's typical target)
    tomorrow = date.today() + timedelta(days=1)
    print(f"Scanning contracts for {tomorrow}...")

    contracts = discover_contracts(
        client, [tomorrow], cities=None,
        min_yes_price=0.03, max_yes_price=0.30,
    )
    contracts = [c for c in contracts if c.market_type == "B"]
    contracts = [c for c in contracts if c.price_source == "bid_ask"]

    print(f"Found {len(contracts)} B contracts with YES < 30c and bid_ask quotes\n")

    if not contracts:
        print("No contracts found. Market may be closed or no contracts match.")
        return

    # Collect spreads
    spreads_cents: list[float] = []
    records: list[dict] = []

    for c in contracts:
        if c.spread_cents is not None:
            spread = c.spread_cents
        elif c.no_ask is not None and c.no_bid is not None:
            spread = int(round((c.no_ask - c.no_bid) * 100))
        else:
            spread = None

        # Also fetch full orderbook for depth info
        try:
            ob = client.get_orderbook(c.ticker, depth=5)
        except Exception:
            ob = {}

        record = {
            "ticker": c.ticker,
            "city": c.city,
            "yes_price": round(c.yes_price, 4),
            "no_price": round(c.no_price, 4),
            "yes_bid": c.yes_bid,
            "yes_ask": c.yes_ask,
            "no_bid": c.no_bid,
            "no_ask": c.no_ask,
            "spread_cents": spread,
            "volume": c.volume,
        }

        if spread is not None:
            spreads_cents.append(float(spread))

        records.append(record)

    # Analysis
    if spreads_cents:
        arr = np.array(spreads_cents)
        print(f"  {'Metric':<30s}  {'Value':>8s}")
        print(f"  {'-' * 42}")
        print(f"  {'Contracts with spreads':<30s}  {len(arr):>8d}")
        print(f"  {'Mean spread (cents)':<30s}  {np.mean(arr):>8.2f}")
        print(f"  {'Median spread (cents)':<30s}  {np.median(arr):>8.2f}")
        print(f"  {'Min spread (cents)':<30s}  {np.min(arr):>8.2f}")
        print(f"  {'Max spread (cents)':<30s}  {np.max(arr):>8.2f}")
        print(f"  {'Std spread (cents)':<30s}  {np.std(arr):>8.2f}")
        print(f"  {'Pct <= 1c spread':<30s}  {np.mean(arr <= 1) * 100:>7.1f}%")
        print(f"  {'Pct <= 2c spread':<30s}  {np.mean(arr <= 2) * 100:>7.1f}%")
        print()

        # Compare against replay proxy
        half_spread_mean = np.mean(arr) / 2.0
        print(f"  Replay proxy (half-spread):     {REPLAY_SPREAD_PROXY_CENTS:.1f}c")
        print(f"  Actual mean half-spread:         {half_spread_mean:.2f}c")
        delta = half_spread_mean - REPLAY_SPREAD_PROXY_CENTS
        if abs(delta) < 0.3:
            verdict = "REASONABLE — proxy is within 0.3c of actual"
        elif delta > 0:
            verdict = f"OPTIMISTIC — replay understates cost by ~{delta:.1f}c/contract"
        else:
            verdict = f"CONSERVATIVE — replay overstates cost by ~{abs(delta):.1f}c/contract"
        print(f"  Verdict:                         {verdict}")

        # Bucket analysis by YES price
        print(f"\n  Spread by YES price bucket:")
        print(f"  {'Bucket':<12s} {'N':>5s} {'Mean':>6s} {'Median':>8s} {'Max':>6s}")
        print(f"  {'-' * 40}")
        for label, lo, hi in [("<10c", 0, 0.10), ("10-15c", 0.10, 0.15),
                                ("15-20c", 0.15, 0.20), ("20-30c", 0.20, 0.30)]:
            bucket = [r for r in records
                      if r["spread_cents"] is not None
                      and lo <= r["yes_price"] < hi]
            if bucket:
                bspreads = [r["spread_cents"] for r in bucket]
                print(f"  {label:<12s} {len(bspreads):>5d} "
                      f"{np.mean(bspreads):>5.1f}c {np.median(bspreads):>7.1f}c "
                      f"{max(bspreads):>5.0f}c")
    else:
        print("  No spread data available.")

    # Save results
    if args.output:
        out_path = ROOT / "data" / args.output
        out_path.parent.mkdir(parents=True, exist_ok=True)
        result = {
            "date": str(tomorrow),
            "n_contracts": len(contracts),
            "n_with_spreads": len(spreads_cents),
            "replay_proxy_cents": REPLAY_SPREAD_PROXY_CENTS,
            "stats": {
                "mean_spread_cents": round(float(np.mean(spreads_cents)), 2) if spreads_cents else None,
                "median_spread_cents": round(float(np.median(spreads_cents)), 2) if spreads_cents else None,
            },
            "contracts": records,
        }
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\n  Results saved to {out_path}")


if __name__ == "__main__":
    main()
