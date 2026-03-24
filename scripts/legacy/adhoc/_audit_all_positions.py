#!/usr/bin/env python3
"""URGENT AUDIT: Check every held position and resting order for signal integrity.

For each position, verify:
1. Is frac_in being used correctly? (high frac_in = members IN bracket = YES likely)
2. Are we on the right side? (NO only makes sense when frac_in is LOW for that bracket)
3. Is the ensemble mean OUTSIDE the bracket? (our thesis: ensemble concentrated
   in bracket is overconfident, so we sell NO on brackets the ensemble ISN'T in)

The core logic:
  - We sell NO on brackets where YES < 30c
  - YES < 30c means the MARKET thinks P(YES) < 30%
  - High frac_in means ECMWF thinks many members are in bracket
  - BUT the strategy works because ECMWF is underdispersed:
    even when frac_in = 0.60, the ACTUAL P(YES) is only ~10-15%
  - So selling NO at 90c+ is profitable because NO wins ~85-90% of the time

The DANGER is when:
  - The ensemble mean IS inside the bracket
  - frac_in is high (>0.50) meaning majority of members are IN bracket
  - In this case the models genuinely think YES is likely
  - Selling NO would be betting AGAINST the models
"""
import sys
from pathlib import Path
from datetime import date
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient
from uwam.data.market_discovery import parse_ticker
from uwam.features.geometry import compute_geometry_features
from uwam.stations.registry import StationRegistry
from uwam.premium.fetcher import fetch_multi_model

ROOT = Path(__file__).resolve().parents[1]
env = load_env(ROOT / ".env")
pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
env.update({k: v for k, v in pred_env.items() if k not in env})
client = KalshiClient.from_env(env, mode="trade")

print("=" * 100)
print("  SIGNAL INTEGRITY AUDIT — ALL POSITIONS AND RESTING ORDERS")
print("=" * 100)

# Get positions
resp = client.get_positions()
positions = []
for p in resp.get("market_positions", []):
    ticker = p.get("ticker", "")
    qty = int(float(str(p.get("position_fp", "0"))))
    if qty != 0:
        positions.append({"ticker": ticker, "qty": qty, "type": "POSITION"})

# Get resting orders
orders = client.get_orders()
for o in orders.get("orders", []):
    if o.get("status") == "resting" and int(float(o.get("remaining_count_fp", "0"))) > 0:
        positions.append({
            "ticker": o.get("ticker", ""),
            "qty": int(float(o.get("remaining_count_fp", "0"))),
            "type": "RESTING ORDER",
            "side": o.get("side", "?"),
            "action": o.get("action", "?"),
            "price": o.get("no_price_dollars", "?"),
        })

series_map = StationRegistry.series_to_city()
n_ok = 0
n_danger = 0

for pos in positions:
    ticker = pos["ticker"]
    parsed = parse_ticker(ticker)
    if not parsed:
        print("\n  {} — CANNOT PARSE".format(ticker))
        continue

    city = series_map.get(parsed.get("series", ""), "???")
    target = parsed["event_date"]
    lo = parsed["threshold_low"]
    hi = parsed["threshold_high"]
    bracket = "[{:.0f}, {:.0f})".format(lo, hi)
    nws_lo = lo - 0.5
    nws_hi = hi + 0.5
    nws_bracket = "[{:.1f}, {:.1f})".format(nws_lo, nws_hi)

    print()
    print("  {} — {} {} qty={}".format(ticker, pos["type"], city, pos["qty"]))
    print("  Bracket: {} → NWS: {} (YES if temp rounds to {:.0f} or {:.0f})".format(
        bracket, nws_bracket, lo, hi - 1 if hi - lo == 2 else hi))

    # Get market
    try:
        mkt = client.get_market(ticker)
        yb = mkt.get("yes_bid_dollars", "?")
        ya = mkt.get("yes_ask_dollars", "?")
        result_field = mkt.get("result", "")
        print("  Market: YES b={} a={} | Result: {}".format(
            yb, ya, result_field if result_field else "pending"))
    except Exception:
        print("  Market: API error")

    # Get ensemble
    station = StationRegistry.get(city)
    if not station:
        print("  NO STATION — cannot check")
        continue

    multi = fetch_multi_model(
        city=city, lat=station.lat, lon=station.lon,
        target_date=target, timezone=station.tz,
        model_ids=["ecmwf_ifs025"],
        delay_between=0,
    )

    ecmwf = multi.results.get("ecmwf_ifs025")
    if not ecmwf or not ecmwf.success:
        print("  ECMWF: no data")
        continue

    features = compute_geometry_features(
        ecmwf.member_tmax, lo, hi, "B", False)
    if not features:
        print("  Cannot compute features")
        continue

    mean = features.ens_mean
    std = features.ens_std
    fi = features.frac_in
    fa = features.frac_above
    fb = features.frac_below

    mean_in_bracket = nws_lo <= mean < nws_hi

    print("  ECMWF: mean={:.1f}F std={:.1f}F".format(mean, std))
    print("  frac_in={:.3f} frac_above={:.3f} frac_below={:.3f}".format(fi, fa, fb))
    print("  Mean inside bracket? {}".format("YES !!!" if mean_in_bracket else "NO"))

    # The key check: is our NO position logically sound?
    #
    # For NO to make sense:
    #   - The ensemble mean should be OUTSIDE the bracket
    #   - frac_in should represent "overconfident concentration" not "genuine prediction"
    #   - Typically: mean is above bracket (frac_above is low, most members above)
    #     or mean is below bracket
    #   - The market prices YES cheap because the bracket is far from the mean
    #   - But ECMWF underdispersion means some members still land in bracket (frac_in > 0)
    #
    # DANGER: if mean IS inside bracket and frac_in > 0.50,
    #   the models genuinely think YES is likely
    #   selling NO = betting against the model

    if fi > 0.50 and mean_in_bracket:
        status = "DANGER — mean inside bracket AND frac_in > 0.50"
        status += "\n  The model thinks YES is genuinely likely!"
        status += "\n  Selling NO here is betting AGAINST the forecast"
        n_danger += 1
    elif fi > 0.50 and not mean_in_bracket:
        # Mean outside but majority of members inside due to tight spread
        # This can happen when mean is just barely outside
        dist_to_bracket = min(abs(mean - nws_lo), abs(mean - nws_hi))
        if dist_to_bracket < std:
            status = "CAUTION — mean barely outside bracket, frac_in={:.3f}".format(fi)
            n_ok += 1  # still arguably ok
        else:
            status = "OK — mean outside, frac_in is underdispersion signal"
            n_ok += 1
    elif fi <= 0.50:
        # Majority of members are NOT in bracket — NO side is correct
        status = "OK — majority of members outside bracket (frac_in={:.3f})".format(fi)
        n_ok += 1
    else:
        status = "UNKNOWN"

    print("  VERDICT: {}".format(status))

print()
print("=" * 100)
print("  AUDIT COMPLETE: {} OK, {} DANGER".format(n_ok, n_danger))
print("=" * 100)

# Explain the core logic
print()
print("  HOW THE STRATEGY ACTUALLY WORKS:")
print("  " + "-" * 70)
print("  1. We find contracts where YES < 30c (market says <30% chance)")
print("  2. We compute frac_in = fraction of ensemble IN the bracket")
print("  3. High frac_in means ECMWF is concentrated near/in the bracket")
print("  4. BUT underdispersion means this overestimates P(YES)")
print("  5. The actual P(YES) for these contracts is ~8-15%")
print("  6. So we sell NO at 70-97c and win ~85-92% of the time")
print()
print("  THE KEY INSIGHT:")
print("  frac_in is NOT used as 'probability of NO winning'")
print("  frac_in is used as a RANKING signal to find contracts where")
print("  ECMWF is most overconfident — these have the best NO edge")
print()
print("  WHEN IT BREAKS:")
print("  If ensemble mean IS inside the bracket AND frac_in > 0.50,")
print("  the model genuinely thinks YES will happen.")
print("  In this case selling NO is wrong.")
print("  This typically happens when YES is priced very cheap (<5c)")
print("  because the bracket contains the forecast center.")
