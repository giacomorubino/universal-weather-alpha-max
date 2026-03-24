#!/usr/bin/env python3
"""Quick check: are Mar 24 contracts listed and is ensemble data available?"""
import sys
from pathlib import Path
from datetime import date, datetime
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient
from uwam.data.market_discovery import discover_contracts
from uwam.forecasts.tmax_extractor import extract_member_tmax_v3
from uwam.stations.registry import StationRegistry

ROOT = Path(__file__).resolve().parents[1]
env = load_env(ROOT / ".env")
pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
env.update({k: v for k, v in pred_env.items() if k not in env})
client = KalshiClient.from_env(env, mode="read")

target = date(2026, 3, 24)
now = datetime.now(ZoneInfo("America/New_York"))
print("Time: {} | Checking Mar 24".format(now.strftime("%I:%M:%S %p ET")))

# Check contracts
contracts = discover_contracts(client, [target], cities=None,
                                min_yes_price=0.03, max_yes_price=0.30)
contracts = [c for c in contracts if c.market_type == "B"
             and c.city not in {"Boston", "Phoenix"}
             and c.price_source == "bid_ask"]
print("Mar 24 contracts: {} B (bid_ask, YES<30c)".format(len(contracts)))

if contracts:
    cities = sorted(set(c.city for c in contracts))
    print("Cities: {}".format(", ".join(cities)))

    # Check ensemble for one city
    station = StationRegistry.get("Austin")
    members = extract_member_tmax_v3(
        lat=station.lat, lon=station.lon,
        target_date=target, timezone=station.tz, timeout=20)
    if members is not None:
        valid = members[np.isfinite(members)]
        print("Austin ensemble: {} valid members, mean={:.1f}F, std={:.1f}F".format(
            len(valid), np.mean(valid), np.std(valid)))
    else:
        print("Austin ensemble: NO DATA yet")
else:
    print("No Mar 24 contracts available yet")
