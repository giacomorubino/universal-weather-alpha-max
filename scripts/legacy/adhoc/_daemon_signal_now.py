#!/usr/bin/env python3
"""Full daemon signal scan + multi-model overlay for current market."""
import sys
import time
from pathlib import Path
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient
from uwam.data.market_discovery import discover_contracts
from uwam.features.geometry import compute_geometry_features
from uwam.signals.scorer import FracInScorer
from uwam.stations.registry import StationRegistry
from uwam.risk.sizing import kalshi_fee
from uwam.premium.fetcher import fetch_multi_model
from uwam.premium.disagreement import compute_disagreement, should_veto_trade
from uwam.premium.mixture import compute_mixture_price, skill_prior_weights

ROOT = Path(__file__).resolve().parents[1]
ET = ZoneInfo("America/New_York")
CITY_EXCLUDE = {"Boston", "Phoenix"}
MIN_FRAC_IN = 0.55
FIXED_NOTIONAL = 50.0

now_et = datetime.now(ET)
targets = [date(2026, 3, 22), date(2026, 3, 23)]

env = load_env(ROOT / ".env")
pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
env.update({k: v for k, v in pred_env.items() if k not in env})
client = KalshiClient.from_env(env, mode="trade")

bal = client.get_balance()
print("=" * 110)
print("  UWAM DAEMON SIGNAL SCAN + MULTI-MODEL OVERLAY")
print("  Time: {}".format(now_et.strftime("%I:%M:%S %p ET, %A %B %d")))
print("  Balance: ${:.2f}".format(bal.get("balance", 0) / 100))
print("=" * 110)

# Get held positions
resp = client.get_positions()
held = {}
for p in resp.get("market_positions", []):
    ticker = p.get("ticker", "")
    qty = int(float(str(p.get("position_fp", "0"))))
    if qty != 0:
        held[ticker] = qty

print("  Held positions: {}".format(len(held)))
for t, q in sorted(held.items()):
    print("    {}: {}".format(t, q))

weights = skill_prior_weights()

# Check orders too
orders = client.get_orders()
resting = [o for o in orders.get("orders", [])
           if o.get("status") == "resting" and int(float(o.get("remaining_count_fp", "0"))) > 0]
if resting:
    print("\n  Resting orders: {}".format(len(resting)))
    for o in resting:
        print("    {} {} {} {}x @NO${} remaining={}".format(
            o.get("ticker", ""), o.get("action", ""), o.get("side", ""),
            o.get("initial_count_fp", ""), o.get("no_price_dollars", ""),
            o.get("remaining_count_fp", "")))

for target in targets:
    print()
    print("=" * 110)
    print("  TARGET: {}".format(target))
    print("=" * 110)

    contracts = discover_contracts(
        client, [target], cities=None,
        min_yes_price=0.03, max_yes_price=0.30,
    )
    contracts = [c for c in contracts if c.market_type == "B"
                 and c.city not in CITY_EXCLUDE
                 and c.price_source == "bid_ask"]
    print("  Discovered: {} B contracts".format(len(contracts)))

    if not contracts:
        print("  No contracts found for this date")
        continue

    cities = sorted(set(c.city for c in contracts))
    print("  Cities: {} — {}".format(len(cities), ", ".join(cities)))

    # Fetch multi-model
    print("\n  Fetching 4-model ensembles...")
    city_multi = {}
    city_ecmwf = {}
    for city in cities:
        station = StationRegistry.get(city)
        if not station:
            continue
        multi = fetch_multi_model(
            city=city, lat=station.lat, lon=station.lon,
            target_date=target, timezone=station.tz,
            delay_between=1.5,
        )
        city_multi[city] = multi
        if "ecmwf_ifs025" in multi.results and multi.results["ecmwf_ifs025"].success:
            city_ecmwf[city] = multi.results["ecmwf_ifs025"].member_tmax

        means = multi.model_means
        if means:
            spread = max(means.values()) - min(means.values())
            print("    {:<18s} {}/4 models | spread={:.1f}F | {}".format(
                city, multi.n_models_ok, spread,
                ", ".join("{}={:.1f}".format(k.split("_")[0], v) for k, v in means.items())))

    # Score all contracts
    signals = []
    for contract in contracts:
        city = contract.city
        ecmwf_members = city_ecmwf.get(city)
        multi = city_multi.get(city)

        if ecmwf_members is None:
            continue
        valid = ecmwf_members[np.isfinite(ecmwf_members)]
        if len(valid) < 30:
            continue

        features = compute_geometry_features(
            ecmwf_members, contract.threshold_low, contract.threshold_high,
            contract.market_type, contract.is_lower_tail,
        )
        if features is None:
            continue

        mix_fi = features.frac_in
        disagree_R = 0.0
        spread_f = 0.0
        veto = False
        frac_in_min = features.frac_in
        frac_in_max = features.frac_in

        if multi and multi.n_models_ok >= 2:
            mix_result = compute_mixture_price(
                multi, contract.ticker, contract.threshold_low, contract.threshold_high,
                weights=weights, yes_price=contract.yes_price,
                no_price=1.0 - (contract.yes_bid or contract.yes_price),
            )
            if np.isfinite(mix_result.frac_in_mixture):
                mix_fi = mix_result.frac_in_mixture

            disagree = compute_disagreement(
                multi, contract.ticker,
                contract.threshold_low, contract.threshold_high,
            )
            disagree_R = disagree.R if np.isfinite(disagree.R) else 0.0
            spread_f = disagree.max_min_spread if np.isfinite(disagree.max_min_spread) else 0.0
            frac_in_min = disagree.frac_in_min if disagree.frac_in_min is not None else features.frac_in
            frac_in_max = disagree.frac_in_max if disagree.frac_in_max is not None else features.frac_in
            veto, _ = should_veto_trade(disagree)

        held_str = "HELD" if contract.ticker in held else ""
        signals.append({
            "ticker": contract.ticker, "city": city,
            "ecmwf_fi": features.frac_in, "mix_fi": mix_fi,
            "R": disagree_R, "spread_f": spread_f, "veto": veto,
            "fi_min": frac_in_min, "fi_max": frac_in_max,
            "yes": contract.yes_price,
            "no": 1.0 - (contract.yes_bid or contract.yes_price),
            "spread_c": contract.spread_cents,
            "vol": contract.volume,
            "held": held_str,
            "ens_mean": features.ens_mean,
            "ens_std": features.ens_std,
        })

    signals.sort(key=lambda s: s["ecmwf_fi"], reverse=True)

    n_show = min(20, len(signals))
    print()
    print("  {:>3s} {:<36s} {:<14s} {:>6s} {:>6s} {:>5s} {:>7s} {:>5s} {:>5s} {:>6s} {}".format(
        "#", "Ticker", "City", "ECMWF", "Mix", "R", "Spread", "YES", "NO", "EnsMn", "Status"))
    print("  " + "-" * 115)

    for i, s in enumerate(signals[:n_show]):
        parts = []
        if s["ecmwf_fi"] >= MIN_FRAC_IN:
            parts.append("PASS")
        if s["veto"]:
            parts.append("VETO")
        if s["held"]:
            parts.append("HELD")
        if s["ecmwf_fi"] >= MIN_FRAC_IN and not s["veto"] and not s["held"]:
            parts.append(">>> NEW")

        spread_s = "{}c".format(s["spread_c"]) if s["spread_c"] is not None else "-"
        print("  {:>3d} {:<36s} {:<14s} {:>6.3f} {:>6.3f} {:>5.2f} {:>6.1f}F ${:.2f} ${:.2f} {:>5.1f}F {}".format(
            i + 1, s["ticker"], s["city"], s["ecmwf_fi"], s["mix_fi"],
            s["R"], s["spread_f"], s["yes"], s["no"], s["ens_mean"],
            " ".join(parts)))

    passing = [s for s in signals if s["ecmwf_fi"] >= MIN_FRAC_IN]
    actionable = [s for s in passing if not s["veto"] and not s["held"]]

    print()
    print("  ECMWF >= 0.55: {} | Vetoed: {} | Held: {} | NEW actionable: {}".format(
        len(passing),
        sum(1 for s in passing if s["veto"]),
        sum(1 for s in passing if s["held"]),
        len(actionable)))

    if actionable:
        print()
        print("  ACTIONABLE SIGNALS:")
        for s in actionable:
            n = int(min(FIXED_NOTIONAL, 200.0) / s["no"]) if s["no"] > 0.01 else 0
            cost = n * s["no"]
            fee = kalshi_fee(n, int(round(s["yes"] * 100)), 0.07)
            print("    {} {} | ecmwf={:.3f} mix={:.3f} R={:.2f} fi_range=[{:.2f},{:.2f}]".format(
                s["ticker"], s["city"], s["ecmwf_fi"], s["mix_fi"], s["R"],
                s["fi_min"], s["fi_max"]))
            print("      {}x NO @${:.2f} = ${:.2f} + ${:.2f} fee | ens_mean={:.1f}F std={:.1f}F".format(
                n, s["no"], cost, fee, s["ens_mean"], s["ens_std"]))

print()
print("=" * 110)
