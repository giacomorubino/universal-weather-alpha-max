#!/usr/bin/env python3
"""Full analysis of Philadelphia B73.5 position."""
import sys
from pathlib import Path
from datetime import date
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient
from uwam.premium.fetcher import fetch_multi_model
from uwam.premium.disagreement import compute_disagreement, should_veto_trade
from uwam.premium.mixture import compute_mixture_price, skill_prior_weights
from uwam.features.geometry import compute_geometry_features
from uwam.stations.registry import StationRegistry

ROOT = Path(__file__).resolve().parents[1]
env = load_env(ROOT / ".env")
pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
env.update({k: v for k, v in pred_env.items() if k not in env})
client = KalshiClient.from_env(env, mode="trade")

ticker = "KXHIGHPHIL-26MAR22-B73.5"
station = StationRegistry.get("Philadelphia")
target = date(2026, 3, 22)

# ── Market state ──
mkt = client.get_market(ticker)
yb = mkt.get("yes_bid_dollars", "?")
ya = mkt.get("yes_ask_dollars", "?")
result_field = mkt.get("result", "")

print("PHILADELPHIA B73.5 — Full Position Analysis")
print("=" * 80)
print()
print("MARKET STATE:")
print("  YES bid={} ask={}".format(yb, ya))
print("  Result: {}".format(result_field if result_field else "not settled"))
print("  Status: {}".format(mkt.get("status", "?")))

# ── Our position ──
pos = client.get_positions(ticker=ticker)
for p in pos.get("market_positions", []):
    if p.get("ticker") == ticker:
        qty = int(float(str(p.get("position_fp", "0"))))
        exp = p.get("market_exposure_dollars", "?")
        fees = p.get("fees_paid_dollars", "?")
        print("  Position: {} NO".format(qty))
        print("  Exposure: ${}".format(exp))
        print("  Fees paid: ${}".format(fees))

# ── Multi-model ensemble ──
print()
print("MULTI-MODEL ENSEMBLE:")
multi = fetch_multi_model(
    city="Philadelphia", lat=station.lat, lon=station.lon,
    target_date=target, timezone=station.tz, delay_between=1.5,
)

for mid, r in multi.results.items():
    if r.success:
        features = compute_geometry_features(
            r.member_tmax, 72.0, 74.0, "B", False)
        fi = features.frac_in if features else -1
        nws_lo, nws_hi = 71.5, 74.5
        valid = r.member_tmax[np.isfinite(r.member_tmax)]
        n_in = int(np.sum((valid >= nws_lo) & (valid < nws_hi)))
        n_below = int(np.sum(valid < nws_lo))
        n_above = int(np.sum(valid >= nws_hi))
        print("  {:<20s} mean={:.1f}F std={:.1f}F frac_in={:.3f}".format(
            mid, r.ens_mean, r.ens_std, fi))
        print("  {:20s} range=[{:.1f},{:.1f}] | in={}/{} below={} above={}".format(
            "", np.min(valid), np.max(valid), n_in, len(valid), n_below, n_above))
    else:
        print("  {:<20s} FAIL: {}".format(mid, r.error))

# ── Disagreement ──
disagree = compute_disagreement(multi, ticker, 72.0, 74.0)
veto, reason = should_veto_trade(disagree)
print()
print("DISAGREEMENT:")
print("  mu_bar={:.1f}F | R={:.2f} | spread={:.1f}F".format(
    disagree.mu_bar, disagree.R, disagree.max_min_spread))
print("  frac_in: consensus={:.3f} std={:.3f} range=[{:.3f},{:.3f}]".format(
    disagree.frac_in_consensus, disagree.frac_in_std,
    disagree.frac_in_min, disagree.frac_in_max))
print("  Gates: mean={} R={} frac_in={}".format(
    disagree.mean_gate_triggered, disagree.R_gate_triggered,
    disagree.frac_in_gate_triggered))
print("  Veto: {} | {}".format(veto, reason))

# ── Mixture ──
weights = skill_prior_weights()
mix = compute_mixture_price(multi, ticker, 72.0, 74.0, weights=weights,
                             yes_price=float(yb) if yb != "?" else None)
print()
print("MIXTURE PRICING:")
print("  ECMWF frac_in:     {:.3f}".format(mix.ecmwf_frac_in or 0))
print("  Mixture frac_in:   {:.3f}".format(
    mix.frac_in_mixture if np.isfinite(mix.frac_in_mixture) else 0))
print("  Spread-weighted:   {:.3f}".format(
    mix.frac_in_spread_weighted if np.isfinite(mix.frac_in_spread_weighted) else 0))
print("  Model std:         {:.3f}".format(
    mix.frac_in_model_std if np.isfinite(mix.frac_in_model_std) else 0))

# ── PnL scenarios ──
print()
print("PnL SCENARIOS:")
entry_no = 0.72  # from intents.jsonl
qty = 69
fees_paid = 0.82  # from position data

if yb != "?" and ya != "?":
    yb_f = float(yb)
    ya_f = float(ya)
    no_bid = 1.0 - ya_f
    no_ask = 1.0 - yb_f

    sell_pnl = (no_bid - entry_no) * qty - fees_paid
    hold_win = (1.0 - entry_no) * qty - fees_paid
    hold_lose = -(entry_no * qty) - fees_paid

    print("  Entry: {}x NO @{:.0f}c (cost=${:.2f})".format(qty, entry_no*100, entry_no*qty))
    print("  Current: NO bid={:.0f}c ask={:.0f}c".format(no_bid*100, no_ask*100))
    print()
    print("  Scenario 1 — SELL NOW at bid ({:.0f}c):".format(no_bid*100))
    print("    PnL = ${:+.2f}  (lock in {} now)".format(
        sell_pnl, "loss" if sell_pnl < 0 else "gain"))
    print()
    print("  Scenario 2 — HOLD, NO wins (temp NOT in 72-74F bracket):")
    print("    PnL = ${:+.2f}  (collect $1/contract - entry - fees)".format(hold_win))
    print()
    print("  Scenario 3 — HOLD, YES wins (temp IS in 72-74F bracket):")
    print("    PnL = ${:+.2f}  (lose entire entry + fees)".format(hold_lose))
    print()

    # Implied probability from market
    yes_mid = (yb_f + ya_f) / 2
    print("  Market implied P(YES) = {:.1f}% (midpoint)".format(yes_mid * 100))
    print("  Market implied P(NO) = {:.1f}%".format((1 - yes_mid) * 100))

# ── 4.5A skill context ──
print()
print("HISTORICAL CONTEXT (Phase 4.5A):")
print("  Philadelphia ECMWF MAE: 2.04F, bias: -1.09F")
print("  This means ECMWF tends to underforecast Philly by ~1F")
print("  If ECMWF says 74.0F, real temp could be ~75F (above bracket)")
print("  Cold bias HELPS our NO position (pushes real temp higher, OUT of bracket)")
print()
print("  Bracket: [72,74)F settles YES if obs rounds to 72 or 73")
print("  NWS window: [71.5, 74.5)F")
