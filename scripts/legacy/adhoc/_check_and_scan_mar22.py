#!/usr/bin/env python3
"""Position health check + daemon signal dry run — March 22, 2026.

1. Check ALL open positions (market prices + settlement status)
2. Fetch ECMWF ensemble ONLY for cities with active Mar 22 positions
3. Run daemon signal scan (dry) for March 23 opportunities
"""
import sys
import time
from pathlib import Path
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient
from uwam.data.market_discovery import discover_contracts, parse_ticker
from uwam.forecasts.tmax_extractor import extract_member_tmax_v3
from uwam.features.geometry import compute_geometry_features
from uwam.signals.scorer import FracInScorer
from uwam.stations.registry import StationRegistry
from uwam.risk.sizing import kalshi_fee

ROOT = Path(__file__).resolve().parents[1]
TODAY = date(2026, 3, 22)
TOMORROW = date(2026, 3, 23)
ET = ZoneInfo("America/New_York")

# Production constants
CITY_EXCLUDE_WF = {"Boston", "Phoenix"}
MIN_VALID_MEMBERS = 30
MIN_FRAC_IN = 0.55
MAX_YES_PRICE = 0.30
MIN_YES_PRICE = 0.03
FIXED_NOTIONAL = 50.0

# Rate limit: 2.5s between calls, retry once after 10s on 429
RATE_LIMIT_DELAY = 2.5
RETRY_DELAY = 10.0

now_et = datetime.now(ET)
print("=" * 90)
print("  UWAM — Position Health + Signal Scan")
print("  Time: {}".format(now_et.strftime("%I:%M:%S %p ET, %A %B %d")))
print("  Today: {} | Tomorrow: {}".format(TODAY, TOMORROW))
print("=" * 90)

# Connect
env = load_env(ROOT / ".env")
pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
env.update({k: v for k, v in pred_env.items() if k not in env})
client = KalshiClient.from_env(env, mode="trade")

bal = client.get_balance()
balance = bal.get("balance", 0) / 100.0
print("\n  Balance: ${:.2f}".format(balance))

# ── Get ALL open positions ──
resp = client.get_positions()
positions = {}
for p in resp.get("market_positions", []):
    ticker = p.get("ticker", "")
    qty_raw = p.get("position_fp", p.get("position", "0"))
    try:
        qty = int(float(str(qty_raw)))
    except (ValueError, TypeError):
        qty = 0
    if qty != 0:
        parsed = parse_ticker(ticker)
        exposure = float(p.get("market_exposure_dollars", "0") or "0")
        fees = float(p.get("fees_paid_dollars", "0") or "0")
        positions[ticker] = {
            "qty": qty,
            "abs_qty": abs(qty),
            "side": "NO" if qty < 0 else "YES",
            "parsed": parsed,
            "event_date": parsed["event_date"] if parsed else None,
            "exposure": exposure,
            "fees": fees,
        }

# Group by date
by_date = {}
for t, info in positions.items():
    d = info["event_date"]
    if d not in by_date:
        by_date[d] = {}
    by_date[d][t] = info

print("  Open positions: {}".format(len(positions)))
for d in sorted(by_date.keys(), key=lambda x: x if x else date.min):
    print("    {}: {} positions".format(d, len(by_date[d])))

# ══════════════════════════════════════════════════════════════════
#  PART 1: POSITION STATUS (market prices, settlement)
# ══════════════════════════════════════════════════════════════════
series_map = StationRegistry.series_to_city()

def fetch_ensemble_with_retry(station, target_date, city):
    """Fetch ensemble with rate limiting and one retry on 429."""
    for attempt in range(2):
        try:
            members = extract_member_tmax_v3(
                lat=station.lat, lon=station.lon,
                target_date=target_date, timezone=station.tz, timeout=20,
            )
            return members
        except Exception as e:
            if "429" in str(e) and attempt == 0:
                print("      (rate limited, retrying {} in {}s...)".format(city, int(RETRY_DELAY)))
                time.sleep(RETRY_DELAY)
            else:
                raise
    return None

for target_date in sorted(by_date.keys(), key=lambda x: x if x else date.min):
    date_positions = by_date[target_date]
    settled = target_date < TODAY if target_date else False

    print("\n" + "=" * 90)
    label = "SETTLED" if settled else ("TODAY" if target_date == TODAY else "PENDING")
    print("  POSITIONS — {} [{}] ({} positions)".format(target_date, label, len(date_positions)))
    print("=" * 90)

    print("\n  {:<36s} {:<14s} {:>4s} {:>7s} {:>10s} {:>8s} {}".format(
        "Ticker", "City", "Qty", "Side", "YES Price", "Exposure", "Status"))
    print("  " + "-" * 100)

    date_pnl = 0.0
    n_won = 0
    n_lost = 0

    for ticker, pos_info in sorted(date_positions.items()):
        parsed = pos_info["parsed"]
        if not parsed:
            print("  {:<36s} CANNOT PARSE".format(ticker))
            continue

        city = series_map.get(parsed.get("series", ""), "???")
        abs_qty = pos_info["abs_qty"]

        try:
            mkt = client.get_market(ticker)
            result = mkt.get("result", "")
            yb = mkt.get("yes_bid_dollars", "?")
            ya = mkt.get("yes_ask_dollars", "?")

            if result == "no":
                status = "WON (NO settled)"
                cost = pos_info["exposure"]
                revenue = abs_qty * 1.0
                pnl = revenue - cost
                date_pnl += pnl
                n_won += 1
                yes_str = "SETTLED=NO"
            elif result == "yes":
                status = "LOST (YES settled)"
                cost = pos_info["exposure"]
                pnl = -cost
                date_pnl += pnl
                n_lost += 1
                yes_str = "SETTLED=YES"
            else:
                yes_str = "b{}/a{}".format(yb, ya)
                # Evaluate risk based on YES price
                try:
                    yes_ask_f = float(ya) if ya != "?" else None
                    yes_bid_f = float(yb) if yb != "?" else None
                except (ValueError, TypeError):
                    yes_ask_f = None
                    yes_bid_f = None

                if yes_bid_f is not None and yes_bid_f <= 0.05:
                    status = "WINNING (YES<5c)"
                elif yes_ask_f is not None and yes_ask_f >= 0.40:
                    status = "AT RISK (YES>=40c)"
                elif yes_ask_f is not None and yes_ask_f >= 0.30:
                    status = "ELEVATED (YES>=30c)"
                else:
                    status = "OK"

        except Exception as e:
            yes_str = "API ERR"
            status = str(e)[:30]

        print("  {:<36s} {:<14s} {:>4d} {:>7s} {:>10s} ${:>7.2f} {}".format(
            ticker, city, abs_qty, pos_info["side"],
            yes_str, pos_info["exposure"], status))

    if n_won + n_lost > 0:
        print("\n  Settlement: {} won, {} lost, PnL: ${:+.2f}".format(n_won, n_lost, date_pnl))

# ══════════════════════════════════════════════════════════════════
#  PART 2: ENSEMBLE HEALTH CHECK for Mar 22 positions
# ══════════════════════════════════════════════════════════════════
mar22_positions = by_date.get(TODAY, {})
if mar22_positions:
    # Identify cities we need
    cities_needed = set()
    for ticker, pos_info in mar22_positions.items():
        parsed = pos_info["parsed"]
        if parsed:
            city = series_map.get(parsed.get("series", ""), None)
            if city:
                cities_needed.add(city)

    print("\n" + "=" * 90)
    print("  ENSEMBLE HEALTH CHECK — Mar 22 positions")
    print("  Cities needed: {}".format(", ".join(sorted(cities_needed))))
    print("  Fetching with {}s delay to avoid rate limits...".format(RATE_LIMIT_DELAY))
    print("=" * 90)

    ensembles_today = {}
    for city in sorted(cities_needed):
        station = StationRegistry.get(city)
        if station is None:
            print("    {:<18s} NO STATION".format(city))
            continue
        time.sleep(RATE_LIMIT_DELAY)
        try:
            members = fetch_ensemble_with_retry(station, TODAY, city)
            if members is not None:
                valid_n = int(np.sum(np.isfinite(members)))
                if valid_n >= MIN_VALID_MEMBERS:
                    ensembles_today[city] = members
                    print("    {:<18s} {} members, mean={:.1f}F, std={:.1f}F".format(
                        city, valid_n, np.nanmean(members), np.nanstd(members)))
                else:
                    print("    {:<18s} FAIL: only {} valid members".format(city, valid_n))
            else:
                print("    {:<18s} FAIL: no data returned".format(city))
        except Exception as e:
            err = str(e)
            if len(err) > 60:
                err = err[:60] + "..."
            print("    {:<18s} FAIL: {}".format(city, err))

    print("\n  Ensemble results: {}/{} cities loaded".format(
        len(ensembles_today), len(cities_needed)))

    if ensembles_today:
        print("\n  Position frac_in check:")
        print("  {:<36s} {:<14s} {:>7s} {:>7s} {:>6s} {}".format(
            "Ticker", "City", "frac_in", "EnsMn", "EnsStd", "Status"))
        print("  " + "-" * 90)

        for ticker, pos_info in sorted(mar22_positions.items()):
            parsed = pos_info["parsed"]
            if not parsed:
                continue
            city = series_map.get(parsed.get("series", ""), "???")
            members = ensembles_today.get(city)
            if members is None:
                print("  {:<36s} {:<14s} {:>7s} {:>7s} {:>6s} {}".format(
                    ticker, city, "N/A", "N/A", "N/A", "no ensemble"))
                continue

            valid = members[np.isfinite(members)]
            features = compute_geometry_features(
                members, parsed["threshold_low"], parsed["threshold_high"],
                parsed["market_type"], False,
            )
            if features is None:
                print("  {:<36s} {:<14s} {:>7s} {:>7s} {:>6s} {}".format(
                    ticker, city, "ERR", "N/A", "N/A", "feature computation failed"))
                continue

            frac_in = features.frac_in
            if frac_in >= 0.70:
                status = "STRONG"
            elif frac_in >= MIN_FRAC_IN:
                status = "OK (above threshold)"
            elif frac_in >= 0.40:
                status = "WEAKENED — monitor closely"
            else:
                status = "WEAK — EXIT NEEDED"

            print("  {:<36s} {:<14s} {:>7.3f} {:>6.1f}F {:>5.1f}F {}".format(
                ticker, city, frac_in, features.ens_mean, features.ens_std, status))

            nws_lo = parsed["threshold_low"] - 0.5
            nws_hi = parsed["threshold_high"] + 0.5
            n_in = int(np.sum((valid >= nws_lo) & (valid < nws_hi)))
            print("       Bracket [{:.0f},{:.0f})F → NWS [{:.1f},{:.1f})F | {}/{} inside | range [{:.1f}, {:.1f}]F".format(
                parsed["threshold_low"], parsed["threshold_high"],
                nws_lo, nws_hi, n_in, len(valid),
                np.min(valid), np.max(valid)))

# ══════════════════════════════════════════════════════════════════
#  PART 3: DAEMON SIGNAL SCAN (DRY RUN) — MARCH 23
# ══════════════════════════════════════════════════════════════════
print("\n" + "=" * 90)
print("  DAEMON SIGNAL SCAN (DRY RUN) — Target: {}".format(TOMORROW))
print("  Filters: B-only, YES<30c, excl Boston/Phoenix, frac_in>=0.55")
print("=" * 90)

# Discover contracts for tomorrow
try:
    contracts = discover_contracts(
        client, [TOMORROW], cities=None,
        min_yes_price=MIN_YES_PRICE,
        max_yes_price=MAX_YES_PRICE,
    )
    contracts = [c for c in contracts if c.market_type == "B"]
    contracts = [c for c in contracts if c.city not in CITY_EXCLUDE_WF]
    contracts = [c for c in contracts if c.price_source == "bid_ask"]
    print("\n  Discovered {} B contracts for Mar 23".format(len(contracts)))
except Exception as e:
    contracts = []
    print("\n  Discovery failed: {}".format(e))

if not contracts:
    print("  No contracts found for March 23.")
    print("  This may be because:")
    print("    - Markets not yet posted (Sunday → Monday markets may post later)")
    print("    - Kalshi API filtering issue")
    print("    - No weather markets scheduled for this date")
else:
    # Need ensembles for tomorrow's cities
    cities_tomorrow = set(c.city for c in contracts if c.city not in CITY_EXCLUDE_WF)
    print("  Cities to score: {}".format(", ".join(sorted(cities_tomorrow))))

    ensembles_tomorrow = {}
    print("\n  Fetching ensemble for tomorrow ({}s delay)...".format(RATE_LIMIT_DELAY))
    for city in sorted(cities_tomorrow):
        station = StationRegistry.get(city)
        if station is None:
            continue
        time.sleep(RATE_LIMIT_DELAY)
        try:
            members = fetch_ensemble_with_retry(station, TOMORROW, city)
            if members is not None:
                valid_n = int(np.sum(np.isfinite(members)))
                if valid_n >= MIN_VALID_MEMBERS:
                    ensembles_tomorrow[city] = members
                    print("    {:<18s} {} members, mean={:.1f}F, std={:.1f}F".format(
                        city, valid_n, np.nanmean(members), np.nanstd(members)))
                else:
                    print("    {:<18s} FAIL: {} members".format(city, valid_n))
            else:
                print("    {:<18s} FAIL: no data".format(city))
        except Exception as e:
            err = str(e)
            if len(err) > 60:
                err = err[:60] + "..."
            print("    {:<18s} FAIL: {}".format(city, err))

    # Score
    scorer = FracInScorer()
    all_scored = []
    qualifying = []

    for contract in contracts:
        city = contract.city
        members = ensembles_tomorrow.get(city)
        if members is None:
            continue
        valid = members[np.isfinite(members)]
        if len(valid) < MIN_VALID_MEMBERS:
            continue

        features = compute_geometry_features(
            members, contract.threshold_low, contract.threshold_high,
            contract.market_type, contract.is_lower_tail,
        )
        if features is None:
            continue

        candidate = scorer.score_candidate(
            contract_id=contract.ticker, city=city,
            event_date=TOMORROW.isoformat(), market_type=contract.market_type,
            yes_price=contract.yes_price,
            threshold_low=contract.threshold_low,
            threshold_high=contract.threshold_high,
            is_lower_tail=contract.is_lower_tail,
            features=features,
        )
        all_scored.append((candidate, contract))
        if features.frac_in >= MIN_FRAC_IN:
            qualifying.append((candidate, contract))

    all_scored.sort(key=lambda x: x[0].score, reverse=True)
    qualifying.sort(key=lambda x: x[0].score, reverse=True)

    held_set = set(positions.keys())
    new_signals = [(c, con) for c, con in qualifying if c.contract_id not in held_set]

    print("\n  Scored: {} | Pass >=0.55: {} | New: {}".format(
        len(all_scored), len(qualifying), len(new_signals)))

    # Top 15
    n_show = min(15, len(all_scored))
    if n_show > 0:
        print("\n  Top {} by frac_in:".format(n_show))
        print("  {:>3s} {:<36s} {:<14s} {:>7s} {:>5s} {:>5s} {:>4s} {:>5s} {}".format(
            "#", "Ticker", "City", "frac_in", "YES", "NO", "Sprd", "Vol", "Status"))
        print("  " + "-" * 100)

        for i, (c, con) in enumerate(all_scored[:n_show]):
            spread_str = "{}c".format(con.spread_cents) if con.spread_cents is not None else "-"
            held = "HELD" if c.contract_id in held_set else ""
            qual = "NEW" if c.score >= MIN_FRAC_IN and c.contract_id not in held_set else ""
            below = "" if c.score >= MIN_FRAC_IN else "(below)"
            marker = held or qual or below
            print("  {:>3d} {:<36s} {:<14s} {:>7.3f} ${:.2f} ${:.2f} {:>4s} {:>5d} {}".format(
                i + 1, c.contract_id, c.city, c.score,
                c.yes_price, c.no_price, spread_str, con.volume, marker))

    if new_signals:
        print("\n  NEW ACTIONABLE SIGNALS:")
        total_cost = 0
        total_fee = 0
        for c, con in new_signals:
            no_price = c.no_price
            n = int(min(FIXED_NOTIONAL, 200.0) / no_price) if no_price > 0.01 else 0
            cost = n * no_price
            fee = kalshi_fee(n, int(round(c.yes_price * 100)), 0.07)
            total_cost += cost
            total_fee += fee
            print("    {:<36s} {:<14s} frac_in={:.3f} | {}x NO @${:.2f} = ${:.2f}+${:.2f}".format(
                c.contract_id, c.city, c.score, n, no_price, cost, fee))
        print("    Total: ${:.2f}".format(total_cost + total_fee))

# ── Summary ──
total_exposure = sum(info["exposure"] for info in positions.values())
print("\n" + "=" * 90)
print("  ACCOUNT SUMMARY")
print("=" * 90)
print("  Balance:     ${:.2f}".format(balance))
print("  Positions:   {} total".format(len(positions)))
print("  Exposure:    ${:.2f}".format(total_exposure))
print("=" * 90)
