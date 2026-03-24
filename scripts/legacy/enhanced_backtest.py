#!/usr/bin/env python3
"""Enhanced backtest with complete observed Tmax cross-validation.

Now that we have 718 days × 20 cities of observed Tmax, we can:
1. Cross-validate Kalshi settlements vs our own observed Tmax
2. Measure TRUE base rates per city-season-bracket
3. Compute ensemble bias with full coverage
4. Build an observation-based backtest independent of settlements
5. Answer: does the market misprice these brackets BEFORE considering frac_in?
"""
import json
import math
from pathlib import Path
from datetime import date
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats

# Paths
PREDMARKET = Path("/mnt/c/Users/giaco/projects/predmarket/data/weather")
OBS_DIR = Path("/mnt/c/Users/giaco/projects/universal-weather-alpha-max/data/observations_complete")
ENS_DIR = PREDMARKET / "ensemble_forecasts_real_v3"

ENSEMBLE_TO_MARKET = {
    "Atlanta": "Atlanta", "Austin": "Austin", "Boston": "Boston",
    "Chicago": "Chicago", "Dallas": "Dallas", "Denver": "Denver",
    "Houston": "Houston", "Las Vegas": "Las Vegas",
    "Los Angeles": "Los Angeles", "Miami": "Miami",
    "Minneapolis": "Minneapolis", "NYC": "NYC",
    "Philadelphia": "Philadelphia", "Phoenix": "Phoenix",
    "San Francisco": "San Francisco", "Seattle": "Seattle",
    "Washington": "Washington DC",
}

FEE_RATE = 0.07
FIXED_NOTIONAL = 50.0

def kalshi_fee(n, yp_cents):
    p = yp_cents / 100.0
    return math.ceil(FEE_RATE * n * p * (1 - p) * 100) / 100.0

def compute_frac_in(members, lo, hi):
    valid = members[np.isfinite(members)]
    if len(valid) < 10:
        return np.nan
    return float(np.sum((valid >= lo) & (valid < hi))) / len(valid)

def get_season(dt):
    m = dt.month if hasattr(dt, "month") else int(str(dt).split("-")[1])
    if m in (12, 1, 2): return "Winter"
    elif m in (3, 4, 5): return "Spring"
    elif m in (6, 7, 8): return "Summer"
    else: return "Fall"


# ═══════════════════════════════════════════════════════
#  LOAD DATA
# ═══════════════════════════════════════════════════════
print("=" * 110)
print("  ENHANCED BACKTEST — WITH COMPLETE OBSERVED TMAX CROSS-VALIDATION")
print("=" * 110)

# 1. Load observations (718 days × 20 cities)
print("\n  Loading observations...")
city_obs = {}
for fp in sorted(OBS_DIR.glob("*.json")):
    city = fp.stem.replace("_", " ")
    with open(fp) as f:
        data = json.load(f)
    obs = {}
    for r in data:
        if r["tmax_f"] is not None:
            obs[r["date"]] = r["tmax_f"]
    city_obs[city] = obs

print("  Loaded {} cities, {} total obs".format(
    len(city_obs), sum(len(v) for v in city_obs.values())))

# 2. Load markets
print("  Loading markets...")
mkt = pd.read_parquet(PREDMARKET / "kalshi_markets" / "settled_markets_metadata.parquet")
snap = pd.read_parquet(PREDMARKET / "kalshi_markets" / "snapshot_prices_progress.parquet")
mkt = mkt.merge(snap[["ticker", "snapshot_yes_price"]], on="ticker", how="left")
mkt = mkt.dropna(subset=["snapshot_yes_price"])
mkt["event_date"] = pd.to_datetime(mkt["event_date"])
mkt = mkt[(mkt["market_type"] == "B") & (mkt["event_date"] >= "2024-04-01") & (mkt["event_date"] <= "2026-03-09")]
print("  {} B contracts in range".format(len(mkt)))

# 3. Load ensemble
print("  Loading ensemble...")
city_ensembles = {}
for ens_city, mkt_city in ENSEMBLE_TO_MARKET.items():
    fp = ENS_DIR / "{}_ensemble.parquet".format(ens_city)
    if not fp.exists():
        continue
    df = pd.read_parquet(fp)
    df["date"] = pd.to_datetime(df["date"])
    mcols = [c for c in df.columns if c.startswith("member_")]
    date_members = {}
    for _, row in df.iterrows():
        date_members[row["date"].strftime("%Y-%m-%d")] = row[mcols].values.astype(float)
    city_ensembles[mkt_city] = date_members


# ═══════════════════════════════════════════════════════
#  SECTION A: SETTLEMENT CROSS-VALIDATION
# ═══════════════════════════════════════════════════════
print("\n" + "=" * 110)
print("  SECTION A: SETTLEMENT CROSS-VALIDATION")
print("  Do our Open-Meteo observations match Kalshi NWS settlements?")
print("=" * 110)

match_count = 0
mismatch_count = 0
no_obs_count = 0
mismatches = []

for _, row in mkt.iterrows():
    city = row["city"]
    date_str = row["event_date"].strftime("%Y-%m-%d")
    lo, hi = row["threshold_low"], row["threshold_high"]
    kalshi_settlement = row["settlement"]  # 1=YES, 0=NO

    obs = city_obs.get(city, {}).get(date_str)
    if obs is None:
        no_obs_count += 1
        continue

    # NWS round-half-up: observed temp rounded to nearest integer
    obs_rounded = round(obs)
    # B bracket: YES if obs_rounded in [lo, hi) (i.e., {lo, lo+1})
    our_settlement = 1.0 if (obs_rounded >= lo and obs_rounded < hi) else 0.0

    if our_settlement == kalshi_settlement:
        match_count += 1
    else:
        mismatch_count += 1
        mismatches.append({
            "ticker": row["ticker"],
            "city": city,
            "date": date_str,
            "observed_f": obs,
            "rounded": obs_rounded,
            "bracket": "[{}, {})".format(lo, hi),
            "our_call": "YES" if our_settlement else "NO",
            "kalshi": "YES" if kalshi_settlement else "NO",
        })

total_checked = match_count + mismatch_count
print("\n  Checked: {} contracts".format(total_checked))
print("  Match: {} ({:.1f}%)".format(match_count, match_count / total_checked * 100 if total_checked else 0))
print("  Mismatch: {} ({:.1f}%)".format(mismatch_count, mismatch_count / total_checked * 100 if total_checked else 0))
print("  No obs: {}".format(no_obs_count))

if mismatches:
    print("\n  MISMATCHES (first 20):")
    print("  {:>40s} {:>10s} {:>8s} {:>8s} {:>12s} {:>6s} {:>6s}".format(
        "Ticker", "Date", "Obs(F)", "Round", "Bracket", "Ours", "Kalshi"))
    print("  " + "-" * 95)
    for m in mismatches[:20]:
        print("  {:>40s} {:>10s} {:>7.1f}F {:>7d} {:>12s} {:>6s} {:>6s}".format(
            m["ticker"], m["date"], m["observed_f"], m["rounded"],
            m["bracket"], m["our_call"], m["kalshi"]))

    # Analyze mismatch patterns
    near_boundary = sum(1 for m in mismatches
                        if abs(m["observed_f"] - m["rounded"]) > 0.3)
    print("\n  Mismatch analysis:")
    print("    Near rounding boundary (>0.3F from integer): {}".format(near_boundary))
    print("    This suggests coordinate/timezone differences between our obs and NWS")


# ═══════════════════════════════════════════════════════
#  SECTION B: TRUE BASE RATES FROM OBSERVATIONS
# ═══════════════════════════════════════════════════════
print("\n" + "=" * 110)
print("  SECTION B: TRUE BASE RATES — How often does Tmax land in a 2F bracket?")
print("=" * 110)

print("\n  Per city: what fraction of days does Tmax land in ANY given 2F bracket?")
print("  (This is the null hypothesis — the 'edge' of just selling NO)")
print()

city_base_rates = {}
for city, obs_dict in sorted(city_obs.items()):
    if len(obs_dict) < 100:
        continue
    temps = list(obs_dict.values())
    # For each observed temp, would it land in a 2F bracket centered on it?
    # Actually, compute: for each degree value, what fraction of days land there?
    rounded_temps = [round(t) for t in temps]
    from collections import Counter
    counts = Counter(rounded_temps)

    # The base rate for a 2F bracket (covers 2 integer values) at ANY position
    # is roughly 2 / range of temperatures
    temp_range = max(rounded_temps) - min(rounded_temps)
    theoretical_base = 2.0 / temp_range if temp_range > 0 else 0

    # Empirical: avg fraction of days that land in any given 2-degree window
    n_days = len(rounded_temps)
    bracket_probs = []
    for center in range(int(min(rounded_temps)), int(max(rounded_temps)) - 1):
        in_bracket = sum(1 for t in rounded_temps if center <= t < center + 2)
        bracket_probs.append(in_bracket / n_days)

    avg_bracket_prob = np.mean(bracket_probs)
    max_bracket_prob = np.max(bracket_probs)

    city_base_rates[city] = {
        "n_days": n_days,
        "temp_range_f": temp_range,
        "avg_bracket_prob": avg_bracket_prob,
        "max_bracket_prob": max_bracket_prob,
        "avg_no_rate": 1 - avg_bracket_prob,
    }

print("  {:>15s} {:>6s} {:>8s} {:>10s} {:>10s} {:>10s}".format(
    "City", "Days", "Range", "Avg P(YES)", "Max P(YES)", "Avg NO%"))
print("  " + "-" * 65)
for city, r in sorted(city_base_rates.items(), key=lambda x: x[1]["avg_bracket_prob"]):
    print("  {:>15s} {:>6d} {:>7.0f}F {:>9.1f}% {:>9.1f}% {:>9.1f}%".format(
        city, r["n_days"], r["temp_range_f"],
        r["avg_bracket_prob"] * 100, r["max_bracket_prob"] * 100,
        r["avg_no_rate"] * 100))

overall_avg = np.mean([r["avg_bracket_prob"] for r in city_base_rates.values()])
print("\n  Overall avg P(YES) for a random 2F bracket: {:.1f}%".format(overall_avg * 100))
print("  Overall avg P(NO): {:.1f}%".format((1 - overall_avg) * 100))
print("  This means: if you sold NO on EVERY bracket, you'd win {:.1f}% of the time".format(
    (1 - overall_avg) * 100))


# ═══════════════════════════════════════════════════════
#  SECTION C: OBSERVATION-BASED BACKTEST (no pseudo-ensemble)
# ═══════════════════════════════════════════════════════
print("\n" + "=" * 110)
print("  SECTION C: OBSERVATION-BASED BACKTEST")
print("  Using real observed Tmax to determine settlements (instead of Kalshi)")
print("=" * 110)

# For each contract, determine settlement from OUR observations
obs_trades = []
for _, row in mkt.iterrows():
    city = row["city"]
    date_str = row["event_date"].strftime("%Y-%m-%d")
    lo, hi = row["threshold_low"], row["threshold_high"]
    yes_price = row["snapshot_yes_price"]

    if yes_price < 0.03 or yes_price > 0.30:
        continue

    obs = city_obs.get(city, {}).get(date_str)
    if obs is None:
        continue

    # Settlement from observations
    obs_rounded = round(obs)
    yes_settled = 1.0 if (obs_rounded >= lo and obs_rounded < hi) else 0.0
    no_settled = 1.0 - yes_settled

    # Get ensemble if available
    members = city_ensembles.get(city, {}).get(date_str)
    frac_in = compute_frac_in(members, lo, hi) if members is not None else np.nan

    obs_trades.append({
        "ticker": row["ticker"],
        "city": city,
        "date": date_str,
        "yes_price": yes_price,
        "lo": lo, "hi": hi,
        "observed": obs,
        "obs_rounded": obs_rounded,
        "no_settled_obs": no_settled,
        "no_settled_kalshi": 1.0 - row["settlement"],
        "frac_in": frac_in,
        "ens_mean": float(np.mean(members[np.isfinite(members)])) if members is not None and len(members[np.isfinite(members)]) > 0 else np.nan,
    })

odf = pd.DataFrame(obs_trades)
print("\n  Total tradeable contracts with obs: {}".format(len(odf)))

# Agreement rate between our obs and Kalshi
agree = (odf["no_settled_obs"] == odf["no_settled_kalshi"]).mean()
print("  Obs-Kalshi agreement rate: {:.1f}%".format(agree * 100))

# Base rate from observations
print("\n  OBS-BASED BASE RATE (all NO at YES < 30c):")
print("    NO win rate (obs): {:.1f}%".format(odf["no_settled_obs"].mean() * 100))
print("    NO win rate (Kalshi): {:.1f}%".format(odf["no_settled_kalshi"].mean() * 100))

# With frac_in filter
odf_fi = odf[odf["frac_in"] >= 0.55].copy()
if len(odf_fi) > 0:
    print("\n  WITH FRAC_IN >= 0.55:")
    print("    Trades: {}".format(len(odf_fi)))
    print("    NO win rate (obs): {:.1f}%".format(odf_fi["no_settled_obs"].mean() * 100))
    print("    NO win rate (Kalshi): {:.1f}%".format(odf_fi["no_settled_kalshi"].mean() * 100))


# ═══════════════════════════════════════════════════════
#  SECTION D: ENSEMBLE BIAS WITH FULL OBS COVERAGE
# ═══════════════════════════════════════════════════════
print("\n" + "=" * 110)
print("  SECTION D: ENSEMBLE BIAS (Pseudo-Ensemble Mean vs Full Observations)")
print("=" * 110)

bias_records = []
for _, row in odf.iterrows():
    if not np.isnan(row["ens_mean"]):
        bias_records.append({
            "city": row["city"],
            "date": row["date"],
            "ens_mean": row["ens_mean"],
            "observed": row["observed"],
            "error": row["ens_mean"] - row["observed"],
            "season": get_season(date.fromisoformat(row["date"])),
        })

bdf = pd.DataFrame(bias_records)
# Deduplicate by city-date
bdf = bdf.drop_duplicates(subset=["city", "date"])

if len(bdf) > 0:
    print("\n  {:>15s} {:>6s} {:>8s} {:>6s} {:>6s}".format(
        "City", "Count", "Bias(F)", "MAE", "RMSE"))
    print("  " + "-" * 50)
    for city in sorted(bdf["city"].unique()):
        cb = bdf[bdf["city"] == city]
        print("  {:>15s} {:>6d} {:>+7.2f} {:>6.2f} {:>6.2f}".format(
            city, len(cb), cb["error"].mean(),
            cb["error"].abs().mean(),
            np.sqrt((cb["error"] ** 2).mean())))

    print("\n  GLOBAL: {} pairs, bias={:+.2f}F, MAE={:.2f}F, RMSE={:.2f}F".format(
        len(bdf), bdf["error"].mean(), bdf["error"].abs().mean(),
        np.sqrt((bdf["error"] ** 2).mean())))


# ═══════════════════════════════════════════════════════
#  SECTION E: THE BIG QUESTION — Is frac_in adding value
#  BEYOND what price alone tells you?
# ═══════════════════════════════════════════════════════
print("\n" + "=" * 110)
print("  SECTION E: DOES FRAC_IN ADD VALUE BEYOND PRICE?")
print("=" * 110)

# For each price bucket, compare NO rate with/without frac_in filter
price_buckets = [(0.03, 0.10, "3-10c"), (0.10, 0.20, "10-20c"), (0.20, 0.30, "20-30c")]

print("\n  {:>8s} {:>8s} {:>8s} {:>12s} {:>12s} {:>10s}".format(
    "Bucket", "All N", "All NO%", "fi>=0.55 N", "fi>=0.55 NO%", "Incr"))
print("  " + "-" * 65)

for lo_p, hi_p, label in price_buckets:
    all_in_bucket = odf[(odf["yes_price"] >= lo_p) & (odf["yes_price"] < hi_p)]
    fi_in_bucket = all_in_bucket[all_in_bucket["frac_in"] >= 0.55]

    all_nr = all_in_bucket["no_settled_obs"].mean() * 100 if len(all_in_bucket) > 0 else 0
    fi_nr = fi_in_bucket["no_settled_obs"].mean() * 100 if len(fi_in_bucket) > 0 else 0
    incr = fi_nr - all_nr if len(fi_in_bucket) > 0 else 0

    print("  {:>8s} {:>8d} {:>7.1f}% {:>10d} {:>11.1f}% {:>+9.1f}pp".format(
        label, len(all_in_bucket), all_nr,
        len(fi_in_bucket), fi_nr, incr))

# Also test: does PRICE alone predict settlement?
print("\n  PRICE AS PREDICTOR:")
for lo_p, hi_p, label in [(0.03, 0.05, "3-5c"), (0.05, 0.10, "5-10c"),
                           (0.10, 0.15, "10-15c"), (0.15, 0.20, "15-20c"),
                           (0.20, 0.25, "20-25c"), (0.25, 0.30, "25-30c")]:
    sub = odf[(odf["yes_price"] >= lo_p) & (odf["yes_price"] < hi_p)]
    if len(sub) > 0:
        actual_yes = (1 - sub["no_settled_obs"].mean())
        implied_yes = sub["yes_price"].mean()
        print("  {:>8s}: n={:>5d}  market_P(YES)={:.1f}%  actual_P(YES)={:.1f}%  mispricing={:+.1f}pp".format(
            label, len(sub), implied_yes * 100, actual_yes * 100,
            (implied_yes - actual_yes) * 100))


# ═══════════════════════════════════════════════════════
#  SECTION F: WHAT IF WE JUST BET AGAINST THE MARKET?
# ═══════════════════════════════════════════════════════
print("\n" + "=" * 110)
print("  SECTION F: PURE MARKET MISPRICING STRATEGY (no ensemble needed)")
print("  If market systematically overprices YES < 30c, just sell NO")
print("=" * 110)

# Simulate: buy NO on every B contract where YES is 3-30c
# No frac_in, no ensemble, no model
trades = []
for _, row in odf.iterrows():
    yes_cents = int(round(row["yes_price"] * 100))
    no_price = (100 - yes_cents + 0.5) / 100.0  # add 0.5c slippage
    n = int(FIXED_NOTIONAL / no_price) if no_price > 0.01 else 0
    if n <= 0:
        continue

    cost = n * no_price
    fee = kalshi_fee(n, yes_cents)

    if row["no_settled_obs"] == 1.0:
        pnl = n - cost - fee
    else:
        pnl = -cost - fee

    trades.append({
        "city": row["city"],
        "date": row["date"],
        "pnl": pnl,
        "won": row["no_settled_obs"] == 1.0,
        "yes_price": row["yes_price"],
    })

tdf = pd.DataFrame(trades)
daily = tdf.groupby("date")["pnl"].sum()
sharpe = (daily.mean() / daily.std()) * np.sqrt(252) if daily.std() > 0 else 0

print("\n  NO ENSEMBLE, NO FRAC_IN — just sell NO on everything YES < 30c:")
print("    Trades: {}".format(len(tdf)))
print("    Hit Rate: {:.1f}%".format(tdf["won"].mean() * 100))
print("    Total PnL: ${:.2f}".format(tdf["pnl"].sum()))
print("    EV/Trade: ${:.2f}".format(tdf["pnl"].mean()))
print("    Sharpe: {:.2f}".format(sharpe))

# By city
print("\n    {:>15s} {:>6s} {:>7s} {:>10s}".format("City", "Trades", "Hit%", "PnL"))
print("    " + "-" * 45)
for city in sorted(tdf["city"].unique()):
    ct = tdf[tdf["city"] == city]
    print("    {:>15s} {:>6d} {:>6.1f}% ${:>9.2f}".format(
        city, len(ct), ct["won"].mean() * 100, ct["pnl"].sum()))


# ═══════════════════════════════════════════════════════
#  SECTION G: FINAL COMPARISON TABLE
# ═══════════════════════════════════════════════════════
print("\n" + "=" * 110)
print("  SECTION G: FINAL COMPARISON — All Strategies")
print("=" * 110)

print("\n  {:>45s} {:>8s} {:>8s} {:>10s} {:>8s} {:>8s}".format(
    "Strategy", "Trades", "Hit%", "PnL", "EV/Trd", "Sharpe"))
print("  " + "-" * 95)

# 1. Blind NO
print("  {:>45s} {:>8d} {:>7.1f}% ${:>9.2f} ${:>7.2f} {:>8.2f}".format(
    "Blind NO (all YES<30c, no filter)", len(tdf),
    tdf["won"].mean() * 100, tdf["pnl"].sum(), tdf["pnl"].mean(), sharpe))

# 2. Exclude Boston/Phoenix
excl = tdf[~tdf["city"].isin(["Boston", "Phoenix"])]
daily_excl = excl.groupby("date")["pnl"].sum()
sharpe_excl = (daily_excl.mean() / daily_excl.std()) * np.sqrt(252) if daily_excl.std() > 0 else 0
print("  {:>45s} {:>8d} {:>7.1f}% ${:>9.2f} ${:>7.2f} {:>8.2f}".format(
    "Blind NO (excl Boston/Phoenix)", len(excl),
    excl["won"].mean() * 100, excl["pnl"].sum(), excl["pnl"].mean(), sharpe_excl))

# 3. UWAM Daemon
fi_trades = []
for _, row in odf[odf["frac_in"] >= 0.55].iterrows():
    if row["city"] in ("Boston", "Phoenix"):
        continue
    yes_cents = int(round(row["yes_price"] * 100))
    no_price = (100 - yes_cents + 0.5) / 100.0
    n = int(FIXED_NOTIONAL / no_price) if no_price > 0.01 else 0
    if n <= 0:
        continue
    cost = n * no_price
    fee = kalshi_fee(n, yes_cents)
    if row["no_settled_obs"] == 1.0:
        pnl = n - cost - fee
    else:
        pnl = -cost - fee
    fi_trades.append({"date": row["date"], "pnl": pnl,
                       "won": row["no_settled_obs"] == 1.0})

if fi_trades:
    fi_df = pd.DataFrame(fi_trades)
    fi_daily = fi_df.groupby("date")["pnl"].sum()
    fi_sharpe = (fi_daily.mean() / fi_daily.std()) * np.sqrt(252) if fi_daily.std() > 0 else 0
    print("  {:>45s} {:>8d} {:>7.1f}% ${:>9.2f} ${:>7.2f} {:>8.2f}".format(
        "UWAM Daemon (frac_in>=0.55, excl Bos/Phx)", len(fi_df),
        fi_df["won"].mean() * 100, fi_df["pnl"].sum(), fi_df["pnl"].mean(), fi_sharpe))

print("\n" + "=" * 110)
print("  BACKTEST COMPLETE")
print("=" * 110)
