#!/usr/bin/env python3
"""Check Philadelphia market availability on Kalshi."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient
from uwam.data.market_discovery import parse_ticker

ROOT = Path(__file__).resolve().parents[1]
env = load_env(ROOT / ".env")
pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
env.update({k: v for k, v in pred_env.items() if k not in env})
client = KalshiClient.from_env(env, mode="read")

# All Philadelphia markets
print("=== All KXHIGHPHI markets (any status) ===")
all_mkts = client.get_markets_all(series_ticker="KXHIGHPHI")
print(f"Total: {len(all_mkts)}")

by_date = {}
for m in all_mkts:
    ticker = m.get("ticker", "")
    parsed = parse_ticker(ticker)
    if parsed:
        d = str(parsed["event_date"])
        if d not in by_date:
            by_date[d] = []
        by_date[d].append(m)

print(f"Dates with markets: {len(by_date)}")
for d in sorted(by_date.keys())[-10:]:
    mkts = by_date[d]
    statuses = [m.get("status", "?") for m in mkts]
    print(f"  {d}: {len(mkts)} markets — {', '.join(set(statuses))}")

# Specifically check Mar 16
print("\n=== KXHIGHPHI markets for Mar 16 ===")
for d in sorted(by_date.keys()):
    if "2026-03-16" in d:
        for m in by_date[d]:
            ticker = m.get("ticker", "")
            status = m.get("status", "")
            yb = m.get("yes_bid_dollars", "")
            ya = m.get("yes_ask_dollars", "")
            lp = m.get("last_price_dollars", "")
            vol = m.get("volume_fp", "0")
            print(f"  {ticker:<34s} {status:<10s} yb={yb} ya={ya} last={lp} vol={vol}")
        break
else:
    print("  No March 16 markets found for Philadelphia")

# Check what's open
print("\n=== Open KXHIGHPHI markets ===")
open_mkts = [m for m in all_mkts if m.get("status") in ("open", "active")]
print(f"Open: {len(open_mkts)}")
for m in open_mkts[:10]:
    ticker = m.get("ticker", "")
    status = m.get("status", "")
    yb = m.get("yes_bid_dollars", "")
    ya = m.get("yes_ask_dollars", "")
    print(f"  {ticker:<34s} {status:<10s} yb={yb} ya={ya}")
