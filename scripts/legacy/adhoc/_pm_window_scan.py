#!/usr/bin/env python3
"""PM window scan — classic ECMWF daemon signal + multi-model overlay below."""
import sys
from pathlib import Path
from datetime import date, datetime
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient
from uwam.data.market_discovery import discover_contracts
from uwam.features.geometry import compute_geometry_features
from uwam.stations.registry import StationRegistry
from uwam.risk.sizing import kalshi_fee
from uwam.premium.fetcher import fetch_multi_model
from uwam.premium.disagreement import compute_disagreement, should_veto_trade
from uwam.premium.mixture import compute_mixture_price, skill_prior_weights

ROOT = Path(__file__).resolve().parents[1]
ET = ZoneInfo("America/New_York")
CITY_EXCLUDE = {"Boston", "Phoenix"}

env = load_env(ROOT / ".env")
pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
env.update({k: v for k, v in pred_env.items() if k not in env})
client = KalshiClient.from_env(env, mode="trade")

now_et = datetime.now(ET)
target = date(2026, 3, 23)

bal = client.get_balance()
print("=" * 110)
print("  PM WINDOW SCAN — Mar 23 (12z ECMWF)")
print("  Time: {}".format(now_et.strftime("%I:%M:%S %p ET")))
print("  Balance: ${:.2f}".format(bal.get("balance", 0) / 100))
print("=" * 110)

# Held positions
resp = client.get_positions()
held = {}
for p in resp.get("market_positions", []):
    t = p.get("ticker", "")
    q = int(float(str(p.get("position_fp", "0"))))
    if q != 0:
        held[t] = q

# Resting orders
orders = client.get_orders()
resting_tickers = set()
for o in orders.get("orders", []):
    if o.get("status") == "resting" and int(float(o.get("remaining_count_fp", "0"))) > 0:
        resting_tickers.add(o.get("ticker", ""))

# Discover
contracts = discover_contracts(client, [target], cities=None,
                                min_yes_price=0.03, max_yes_price=0.30)
contracts = [c for c in contracts if c.market_type == "B"
             and c.city not in CITY_EXCLUDE
             and c.price_source == "bid_ask"]

cities = sorted(set(c.city for c in contracts))

# Fetch multi-model
print("\n  Fetching 4-model ensembles for {} cities...".format(len(cities)))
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

# ══════════════════════════════════════════════════════════════
#  PART 1: CLASSIC ECMWF DAEMON SIGNAL TABLE
# ══════════════════════════════════════════════════════════════
print()
print("=" * 110)
print("  PART 1: CLASSIC ECMWF DAEMON SIGNAL (frac_in, sorted descending)")
print("=" * 110)

signals = []
for contract in contracts:
    city = contract.city
    ecmwf = city_ecmwf.get(city)
    if ecmwf is None:
        continue
    valid = ecmwf[np.isfinite(ecmwf)]
    if len(valid) < 30:
        continue
    features = compute_geometry_features(
        ecmwf, contract.threshold_low, contract.threshold_high,
        contract.market_type, contract.is_lower_tail)
    if features is None:
        continue

    no_price = 1.0 - (contract.yes_bid or contract.yes_price)
    n = int(50.0 / no_price) if no_price > 0.01 else 0
    fee = kalshi_fee(n, int(round(contract.yes_price * 100)), 0.07)

    status = ""
    if contract.ticker in held:
        status = "HELD"
    elif contract.ticker in resting_tickers:
        status = "RESTING"

    signals.append({
        "ticker": contract.ticker,
        "city": city,
        "bracket": "{:.0f}-{:.0f}".format(contract.threshold_low, contract.threshold_high),
        "frac_in": features.frac_in,
        "ens_mean": features.ens_mean,
        "ens_std": features.ens_std,
        "frac_above": features.frac_above,
        "frac_below": features.frac_below,
        "yes": contract.yes_price,
        "no": no_price,
        "spread_c": contract.spread_cents,
        "vol": contract.volume,
        "n_cts": n,
        "cost": n * no_price,
        "fee": fee,
        "status": status,
    })

signals.sort(key=lambda s: s["frac_in"], reverse=True)

print()
print("  {:>3s} {:<36s} {:<14s} {:>6s} {:>6s} {:>5s} {:>5s} {:>5s} {:>5s} {:>4s} {:>5s} {}".format(
    "#", "Ticker", "City", "frac_in", "EnsMn", "Std", "Above", "Below", "YES", "NO", "Sprd", "Status"))
print("  " + "-" * 115)

for i, s in enumerate(signals):
    spread_s = "{}c".format(s["spread_c"]) if s["spread_c"] is not None else "-"
    marker = ""
    if s["frac_in"] >= 0.55:
        marker = " <<<" if not s["status"] else ""

    print("  {:>3d} {:<36s} {:<14s} {:>6.3f} {:>5.1f}F {:>5.1f} {:>5.3f} {:>5.3f} ${:.2f} ${:.2f} {:>4s} {} {}".format(
        i + 1, s["ticker"], s["city"], s["frac_in"],
        s["ens_mean"], s["ens_std"],
        s["frac_above"], s["frac_below"],
        s["yes"], s["no"], spread_s,
        s["status"], marker))

n_pass = sum(1 for s in signals if s["frac_in"] >= 0.55)
n_new = sum(1 for s in signals if s["frac_in"] >= 0.55 and not s["status"])
print()
print("  Total: {} contracts | ECMWF >= 0.55: {} | New (unheld): {}".format(
    len(signals), n_pass, n_new))

# ══════════════════════════════════════════════════════════════
#  PART 2: MULTI-MODEL DISAGREEMENT OVERLAY
# ══════════════════════════════════════════════════════════════
print()
print("=" * 110)
print("  PART 2: MULTI-MODEL DISAGREEMENT OVERLAY")
print("=" * 110)

# City-level disagreement
print()
print("  CITY-LEVEL DISAGREEMENT:")
print("  {:<18s} {:>6s} {:>7s} {:>5s} {:>6s} {:>6s} {}".format(
    "City", "Models", "Spread", "R", "W", "D2", "Flag"))
print("  " + "-" * 65)

for city in sorted(cities):
    multi = city_multi.get(city)
    if not multi or multi.n_models_ok < 2:
        continue
    means = multi.model_means
    stds = multi.model_stds
    if not means:
        continue
    spread = max(means.values()) - min(means.values())
    n = len(means)
    w = 1.0 / n
    mu_bar = sum(means.values()) * w
    W = sum(s**2 for s in stds.values()) * w
    D2 = sum((m - mu_bar)**2 for m in means.values()) * w
    R = np.sqrt(D2) / np.sqrt(W) if W > 0 else 0
    flag = "HIGH" if spread > 4.0 or R > 1.5 else ""
    print("  {:<18s} {:>6d} {:>6.1f}F {:>5.2f} {:>6.2f} {:>6.2f} {}".format(
        city, n, spread, R, W, D2, flag))

# Contract-level for passing signals
passing = [s for s in signals if s["frac_in"] >= 0.40]
if passing:
    print()
    print("  CONTRACT-LEVEL DISAGREEMENT (frac_in >= 0.40):")
    print("  {:<36s} {:<14s} {:>6s} {:>6s} {:>6s} {:>10s} {:>5s} {}".format(
        "Ticker", "City", "ECMWF", "Mix", "R", "fi_range", "Sprd", "Veto"))
    print("  " + "-" * 100)

    weights = skill_prior_weights()
    for s in passing:
        multi = city_multi.get(s["city"])
        if not multi or multi.n_models_ok < 2:
            continue

        mix_r = compute_mixture_price(
            multi, s["ticker"],
            float(s["bracket"].split("-")[0]),
            float(s["bracket"].split("-")[1]),
            weights=weights,
        )
        disagree = compute_disagreement(
            multi, s["ticker"],
            float(s["bracket"].split("-")[0]),
            float(s["bracket"].split("-")[1]),
        )
        veto, reason = should_veto_trade(disagree)

        mix_fi = mix_r.frac_in_mixture if np.isfinite(mix_r.frac_in_mixture) else 0
        fi_range = "[{:.2f},{:.2f}]".format(
            disagree.frac_in_min if disagree.frac_in_min is not None else 0,
            disagree.frac_in_max if disagree.frac_in_max is not None else 0)
        spread_f = disagree.max_min_spread if np.isfinite(disagree.max_min_spread) else 0
        R = disagree.R if np.isfinite(disagree.R) else 0

        veto_str = "VETO" if veto else "ok"
        print("  {:<36s} {:<14s} {:>6.3f} {:>6.3f} {:>6.2f} {:>10s} {:>4.1f}F {}".format(
            s["ticker"], s["city"], s["frac_in"], mix_fi,
            R, fi_range, spread_f, veto_str))

        # Per-model detail for top signals
        if s["frac_in"] >= 0.50:
            for mv in disagree.model_views:
                tag = " <<<" if mv.model_id == "ecmwf_ifs025" else ""
                print("       {:<20s} mu={:.1f}F std={:.1f}F fi={:.3f}{}".format(
                    mv.model_id, mv.mu, mv.sigma, mv.frac_in, tag))

print()
print("=" * 110)
