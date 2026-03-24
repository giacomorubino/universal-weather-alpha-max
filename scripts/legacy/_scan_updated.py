#!/usr/bin/env python3
"""Updated daemon signal scan with honest parameters."""
import sys
from pathlib import Path
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient
from uwam.data.market_discovery import discover_contracts
from uwam.forecasts.tmax_extractor import extract_member_tmax_v3
from uwam.features.geometry import compute_geometry_features
from uwam.stations.registry import StationRegistry
from uwam.risk.sizing import kalshi_fee

ROOT = Path(__file__).resolve().parents[1]
now_et = datetime.now(ZoneInfo("America/New_York"))

# Updated honest parameters
FIXED_NOTIONAL = 50.0
MAX_PER_TRADE = 200.0
MIN_FRAC_IN = 0.55
CITY_EXCLUDE = {"Boston", "Phoenix"}

env = load_env(ROOT / ".env")
pred_env = Path("/mnt/c/Users/giaco/projects/predmarket/.env")
if pred_env.exists():
    env.update({k: v for k, v in load_env(pred_env).items() if k not in env})
client = KalshiClient.from_env(env, mode="read")

print(f"Time: {now_et.strftime('%H:%M:%S ET')}  |  Updated daemon params")
print(f"Threshold: {MIN_FRAC_IN}  |  Sizing: Fixed ${FIXED_NOTIONAL:.0f}  |  Excluded: {CITY_EXCLUDE}")
print()

for offset in [0, 1]:
    target = date.today() + timedelta(days=offset)
    label = "TODAY (same-day)" if offset == 0 else "TOMORROW (next-day)"

    contracts = discover_contracts(client, [target], min_yes_price=0.03, max_yes_price=0.30)
    contracts = [c for c in contracts if c.market_type == "B" and c.price_source == "bid_ask"]
    contracts = [c for c in contracts if c.city not in CITY_EXCLUDE]

    if not contracts:
        print(f"  {label} ({target}): 0 contracts")
        print()
        continue

    city_members = {}
    scored = []
    failed = []

    for contract in contracts:
        city = contract.city
        if city not in city_members:
            station = StationRegistry.get(city)
            if not station:
                city_members[city] = np.array([])
                continue
            members = extract_member_tmax_v3(
                lat=station.lat, lon=station.lon,
                target_date=target, timezone=station.tz, timeout=20)
            if members is None:
                city_members[city] = np.array([])
                failed.append(city)
                continue
            city_members[city] = members

        members = city_members.get(city, np.array([]))
        valid = members[np.isfinite(members)] if len(members) > 0 else members
        if len(valid) < 30:
            continue

        feat = compute_geometry_features(
            members, contract.threshold_low, contract.threshold_high,
            contract.market_type, contract.is_lower_tail)
        if feat is None:
            continue

        yes_bid = contract.yes_bid
        no_ask = (1.0 - yes_bid) if yes_bid is not None else contract.no_price

        scored.append({
            "ticker": contract.ticker, "city": city,
            "frac_in": feat.frac_in, "ens_mean": feat.ens_mean, "ens_std": feat.ens_std,
            "bracket": f"{contract.threshold_low:.0f}-{contract.threshold_high:.0f}",
            "yes_price": contract.yes_price, "no_ask": no_ask,
            "spread": contract.spread_cents, "volume": contract.volume,
            "n_members": feat.n_members,
            "frac_above": feat.frac_above, "frac_below": feat.frac_below,
        })

    scored.sort(key=lambda x: x["frac_in"], reverse=True)
    qualifying = [s for s in scored if s["frac_in"] >= MIN_FRAC_IN]
    extreme = [s for s in scored if s["frac_in"] >= 0.70]

    print("=" * 110)
    print(f"  {label} ({target})")
    print(f"  Scored: {len(scored)} | Qualifying (>={MIN_FRAC_IN}): {len(qualifying)} | Extreme (>=0.70): {len(extreme)}")
    print("=" * 110)

    if qualifying:
        print()
        print(f"  {'#':>2s} {'Ticker':<34s} {'City':<15s} {'Bracket':>8s} {'frac_in':>7s} "
              f"{'YES':>5s} {'NOask':>5s} {'Sprd':>4s} {'Vol':>5s} "
              f"{'Cts':>4s} {'Cost':>6s} {'EnsMn':>6s} {'In/Ab/Bl':>10s}")
        print(f"  {'-' * 108}")

        total_cost = 0
        total_cts = 0
        for i, s in enumerate(qualifying):
            n = int(min(FIXED_NOTIONAL, MAX_PER_TRADE) / s["no_ask"]) if s["no_ask"] > 0.01 else 0
            cost = n * s["no_ask"]
            total_cost += cost
            total_cts += n
            spread_str = f"{s['spread']}c" if s["spread"] is not None else " -"
            marker = " <<<" if s["frac_in"] >= 0.70 else ""
            dist = f"{s['frac_in']:.0%}/{s['frac_above']:.0%}/{s['frac_below']:.0%}"
            print(f"  {i+1:>2d} {s['ticker']:<34s} {s['city']:<15s} {s['bracket']:>8s} "
                  f"{s['frac_in']:>7.3f} "
                  f"${s['yes_price']:.2f} ${s['no_ask']:.2f} {spread_str:>4s} {s['volume']:>5d} "
                  f"{n:>4d} ${cost:>5.1f} {s['ens_mean']:>5.1f}F {dist:>10s}{marker}")

        print(f"\n  Total: {len(qualifying)} signals, {total_cts} contracts, ${total_cost:.2f} outlay")

        # Detail on extreme edges
        if extreme:
            print(f"\n  EXTREME EDGE DETAIL:")
            for s in extreme:
                city = s["city"]
                m = city_members.get(city, np.array([]))
                v = m[np.isfinite(m)]
                if len(v) == 0:
                    continue
                lo = float(s["bracket"].split("-")[0])
                hi = float(s["bracket"].split("-")[1])
                nws_lo = lo - 0.5
                nws_hi = hi + 0.5
                n_in = int(np.sum((v >= nws_lo) & (v < nws_hi)))
                n_above = int(np.sum(v >= nws_hi))
                n_below = int(np.sum(v < nws_lo))
                print(f"    {s['ticker']} ({s['city']})")
                print(f"      frac_in={s['frac_in']:.3f} | {n_in}/{len(v)} members in [{nws_lo:.1f}, {nws_hi:.1f})F")
                print(f"      Ensemble: mean={s['ens_mean']:.1f}F std={s['ens_std']:.1f}F "
                      f"range=[{np.min(v):.1f}, {np.max(v):.1f}]F")
                print(f"      Market: YES=${s['yes_price']:.2f} NO_ask=${s['no_ask']:.2f} "
                      f"spread={s['spread']}c vol={s['volume']}")
                print()
    else:
        print("\n  No signals pass the updated threshold.")

    if failed:
        print(f"  Failed ensemble: {', '.join(failed)}")
    print()
