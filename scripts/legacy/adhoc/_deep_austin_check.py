#!/usr/bin/env python3
"""Deep analysis of Austin B86.5 Mar 23 position."""
import sys
from pathlib import Path
from datetime import date, datetime
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient
from uwam.premium.fetcher import fetch_multi_model
from uwam.premium.disagreement import compute_disagreement, should_veto_trade
from uwam.features.geometry import compute_geometry_features
from uwam.stations.registry import StationRegistry
from uwam.contracts.settlement_window import settlement_window_hours_utc

ROOT = Path(__file__).resolve().parents[1]
ET = ZoneInfo("America/New_York")
env = load_env(ROOT / ".env")
pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
env.update({k: v for k, v in pred_env.items() if k not in env})
client = KalshiClient.from_env(env, mode="trade")

ticker = "KXHIGHAUS-26MAR23-B86.5"
target = date(2026, 3, 23)
station = StationRegistry.get("Austin")
lo, hi = 86.0, 87.0
nws_lo, nws_hi = 85.5, 87.5

now = datetime.now(ET)
print("=" * 90)
print("  AUSTIN B86.5 MAR 23 — DEEP POSITION ANALYSIS")
print("  Time: {}".format(now.strftime("%I:%M:%S %p ET")))
print("=" * 90)

# ── Position ──
pos = client.get_positions(ticker=ticker)
for p in pos.get("market_positions", []):
    if p.get("ticker") == ticker:
        qty = int(float(str(p.get("position_fp", "0"))))
        exp = p.get("market_exposure_dollars", "?")
        fees = p.get("fees_paid_dollars", "?")
        print("\n  Position: {} NO contracts".format(qty))
        print("  Exposure: ${}".format(exp))
        print("  Fees: ${}".format(fees))

# ── Market ──
mkt = client.get_market(ticker)
yb = float(mkt.get("yes_bid_dollars", "0"))
ya = float(mkt.get("yes_ask_dollars", "0"))
print("\n  Market: YES bid={:.2f} ask={:.2f}".format(yb, ya))
print("  NO bid={:.0f}c ask={:.0f}c".format((1-ya)*100, (1-yb)*100))

# ── Resting orders ──
orders = client.get_orders(ticker=ticker)
for o in orders.get("orders", []):
    if o.get("status") == "resting":
        print("  Resting: {} {} {}x @NO${} remaining={}".format(
            o.get("action"), o.get("side"),
            o.get("initial_count_fp"), o.get("no_price_dollars"),
            o.get("remaining_count_fp")))

# ── Date alignment verification ──
print("\n  DATE ALIGNMENT:")
print("  Contract settles: {} (Mar 23)".format(target))
sw_start, sw_end = settlement_window_hours_utc(station.tz, target)
print("  Settlement window: {} to {} UTC".format(
    sw_start.strftime("%Y-%m-%d %H:%M"), sw_end.strftime("%Y-%m-%d %H:%M")))
print("  Ensemble target_date={} → fetches Mar 22-24 hourly".format(target))
print("  Extracts Tmax within Mar 23 settlement window ✓")

# ── Multi-model ensemble ──
print("\n  MULTI-MODEL ENSEMBLE (fresh fetch):")
multi = fetch_multi_model(
    city="Austin", lat=station.lat, lon=station.lon,
    target_date=target, timezone=station.tz,
    delay_between=1.5,
)

for mid, r in multi.results.items():
    if not r.success:
        print("    {:<20s} FAIL".format(mid))
        continue

    features = compute_geometry_features(r.member_tmax, lo, hi, "B", False)
    if not features:
        continue

    valid = r.member_tmax[np.isfinite(r.member_tmax)]
    n_in = int(np.sum((valid >= nws_lo) & (valid < nws_hi)))
    n_below = int(np.sum(valid < nws_lo))
    n_above = int(np.sum(valid >= nws_hi))

    print("    {:<20s} mean={:.1f}F std={:.1f}F frac_in={:.3f}".format(
        mid, features.ens_mean, features.ens_std, features.frac_in))
    print("    {:20s} range=[{:.1f},{:.1f}] | in={}/{} below={} above={}".format(
        "", np.min(valid), np.max(valid), n_in, len(valid), n_below, n_above))

# ── Disagreement ──
disagree = compute_disagreement(multi, ticker, lo, hi)
print("\n  DISAGREEMENT:")
print("    Consensus mean: {:.1f}F".format(disagree.mu_bar))
print("    Model spread:   {:.1f}F".format(disagree.max_min_spread))
print("    R ratio:        {:.2f}".format(disagree.R))
print("    frac_in range:  [{:.3f}, {:.3f}]".format(
    disagree.frac_in_min, disagree.frac_in_max))
print("    frac_in consns: {:.3f}".format(disagree.frac_in_consensus))

# ECMWF-biased veto check
R = disagree.R if np.isfinite(disagree.R) else 0
spread = disagree.max_min_spread if np.isfinite(disagree.max_min_spread) else 0
veto = R > 2.0 and spread > 6.0
print("    ECMWF-biased veto: {} (R>{} AND spread>{}F required)".format(
    veto, 2.0, 6.0))

# ── Signal strength ──
ecmwf = multi.results.get("ecmwf_ifs025")
if ecmwf and ecmwf.success:
    ef = compute_geometry_features(ecmwf.member_tmax, lo, hi, "B", False)
    if ef:
        print("\n  SIGNAL STRENGTH:")
        print("    ECMWF frac_in:    {:.3f}".format(ef.frac_in))
        if ef.frac_in >= 0.70:
            print("    Tier:             STRONG (>= 0.70) → immediate execution")
        elif ef.frac_in >= 0.55:
            print("    Tier:             STANDARD (0.55-0.70) → passive 1c below")
        else:
            print("    Tier:             BELOW THRESHOLD (<0.55)")

# ── Historical context ──
print("\n  HISTORICAL CONTEXT:")
print("    Austin ECMWF MAE: 1.68F, bias: -0.30F")
print("    ECMWF cold bias means real temp likely ~0.3F warmer")
print("    Bracket [85.5, 87.5)F — 2F wide")
print("    With mean ~87F and real error ~1.7F:")
print("      P(below 85.5) ≈ {:.0f}%".format(
    100 * 0.5 * (1 + np.math.erf((85.5 - 87.0) / (1.7 * np.sqrt(2))))))
print("      P(above 87.5) ≈ {:.0f}%".format(
    100 * (1 - 0.5 * (1 + np.math.erf((87.5 - 87.0) / (1.7 * np.sqrt(2)))))))
print("      P(in bracket) ≈ {:.0f}%".format(
    100 * (0.5 * (1 + np.math.erf((87.5 - 87.0) / (1.7 * np.sqrt(2)))) -
           0.5 * (1 + np.math.erf((85.5 - 87.0) / (1.7 * np.sqrt(2)))))))

# ── PnL scenarios ──
if yb > 0 and ya > 0:
    no_bid = 1.0 - ya
    qty_held = abs(int(float(str(pos.get("market_positions", [{}])[0].get("position_fp", "0")))))
    # Approximate average entry from exposure
    exp_val = float(pos.get("market_positions", [{}])[0].get("market_exposure_dollars", "0"))
    avg_entry = exp_val / qty_held if qty_held > 0 else 0

    print("\n  PnL SCENARIOS (qty={}, avg_entry≈${:.2f}/ct):".format(qty_held, avg_entry))
    print("    Hold, NO wins:  +${:.2f}".format(qty_held * 1.0 - exp_val))
    print("    Hold, YES wins: -${:.2f}".format(exp_val))
    print("    Sell now @{:.0f}c:  ${:+.2f}".format(
        no_bid * 100, (no_bid - avg_entry) * qty_held))

print()
print("=" * 90)
