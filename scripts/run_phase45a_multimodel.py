#!/usr/bin/env python3
"""Phase 4.5A — Multi-model deterministic forecast skill comparison.

Now that we have Previous Runs history for ECMWF, ICON, GEM (720 days),
compare their forecast skill against observed Tmax.

Computes per-model:
  - MAE, RMSE, bias, P95 by city and season
  - Pairwise Diebold-Mariano tests
  - Head-to-head win rates

GFS is NOT available via Previous Runs — we can only compare 3 models.
"""
import sys
import json
from pathlib import Path
from datetime import date

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PREV_RUNS_DIR = ROOT / "data" / "previous_runs"
OBS_DIR = Path("/mnt/c/Users/giaco/projects/predmarket/data/weather/observations")
ANALYTICS = ROOT / "data" / "analytics"
REPORTS = ROOT / "reports"
ANALYTICS.mkdir(parents=True, exist_ok=True)

MODELS = ["ecmwf_ifs025", "icon_seamless", "gem_global"]
SEASON_MAP = {1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
              6: "summer", 7: "summer", 8: "summer", 9: "fall", 10: "fall",
              11: "fall", 12: "winter"}

OBS_FILE_MAP = {
    "NYC": "NYC_observations.parquet",
    "Denver": "Denver_observations.parquet",
    "Chicago": "Chicago_observations.parquet",
    "Austin": "Austin_observations.parquet",
    "Washington": "Washington_observations.parquet",
    "Houston": "Houston_observations.parquet",
    "San Francisco": "San Francisco_observations.parquet",
    "Philadelphia": "Philadelphia_observations.parquet",
    "Phoenix": "Phoenix_observations.parquet",
    "Las Vegas": "Las Vegas_observations.parquet",
    "Dallas": "Dallas_observations.parquet",
    "Boston": "Boston_observations.parquet",
    "Minneapolis": "Minneapolis_observations.parquet",
    "Seattle": "Seattle_observations.parquet",
    "Miami": "Miami_observations.parquet",
    "Los Angeles": "Los Angeles_observations.parquet",
    "Atlanta": "Atlanta_observations.parquet",
    "New Orleans": "New Orleans_observations.parquet",
    "Oklahoma City": "Oklahoma City_observations.parquet",
    "San Antonio": "San Antonio_observations.parquet",
}


def load_all():
    """Load Previous Runs forecasts + observations, join on (city, date)."""
    frames = []
    for model_id in MODELS:
        model_dir = PREV_RUNS_DIR / model_id
        if not model_dir.exists():
            continue
        for f in sorted(model_dir.glob("*.parquet")):
            city = f.stem.replace("_", " ")
            df = pd.read_parquet(f)
            df["city"] = city
            df["model"] = model_id
            df["date"] = pd.to_datetime(df["date"]).dt.date
            frames.append(df[["city", "date", "model", "tmax_forecast"]].copy())

    if not frames:
        print("  ERROR: No Previous Runs data found")
        return pd.DataFrame()

    forecasts = pd.concat(frames, ignore_index=True)

    # Load observations
    obs_frames = []
    for city, fname in OBS_FILE_MAP.items():
        path = OBS_DIR / fname
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        df["city"] = city
        df["date"] = pd.to_datetime(df["date"]).dt.date
        obs_frames.append(df[["city", "date", "observed_tmax"]].copy())

    observations = pd.concat(obs_frames, ignore_index=True)

    # Join
    merged = forecasts.merge(observations, on=["city", "date"], how="inner")
    merged = merged.dropna(subset=["tmax_forecast", "observed_tmax"])
    merged["error"] = merged["tmax_forecast"] - merged["observed_tmax"]
    merged["abs_error"] = merged["error"].abs()
    merged["month"] = pd.to_datetime(merged["date"].astype(str)).dt.month
    merged["season"] = merged["month"].map(SEASON_MAP)

    return merged


def compute_skill(df, model, city="ALL", segment="all"):
    subset = df[df["model"] == model]
    if city != "ALL":
        subset = subset[subset["city"] == city]
    if segment != "all" and segment in SEASON_MAP.values():
        subset = subset[subset["season"] == segment]

    n = len(subset)
    if n < 10:
        return None

    e = subset["error"].values
    ae = subset["abs_error"].values
    return {
        "model": model, "city": city, "segment": segment, "n": n,
        "mae": round(float(np.mean(ae)), 3),
        "rmse": round(float(np.sqrt(np.mean(e**2))), 3),
        "bias": round(float(np.mean(e)), 3),
        "median_ae": round(float(np.median(ae)), 3),
        "p90_ae": round(float(np.percentile(ae, 90)), 3),
        "p95_ae": round(float(np.percentile(ae, 95)), 3),
        "std_error": round(float(np.std(e)), 3),
    }


def diebold_mariano(df, model_a, model_b, city="ALL"):
    """Diebold-Mariano test: are model_a and model_b significantly different?"""
    a = df[df["model"] == model_a]
    b = df[df["model"] == model_b]
    if city != "ALL":
        a = a[a["city"] == city]
        b = b[b["city"] == city]

    # Align on (city, date)
    merged = a[["city", "date", "abs_error"]].merge(
        b[["city", "date", "abs_error"]],
        on=["city", "date"], suffixes=("_a", "_b"),
    )
    if len(merged) < 20:
        return None

    d = merged["abs_error_a"].values - merged["abs_error_b"].values
    n = len(d)
    d_bar = np.mean(d)
    d_var = np.var(d, ddof=1)
    if d_var < 1e-10:
        return None

    dm_stat = d_bar / np.sqrt(d_var / n)
    p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))

    return {
        "model_a": model_a, "model_b": model_b, "city": city,
        "n_paired": n,
        "mean_diff_ae": round(float(d_bar), 4),
        "dm_statistic": round(float(dm_stat), 3),
        "p_value": round(float(p_value), 4),
        "better_model": model_a if d_bar < 0 else model_b,
        "significant_005": p_value < 0.05,
    }


def main():
    print("=" * 110)
    print("  PHASE 4.5A — MULTI-MODEL DETERMINISTIC FORECAST SKILL")
    print("  Models: ECMWF IFS025, ICON Seamless, GEM Global")
    print("  (GFS not available via Previous Runs)")
    print("=" * 110)

    data = load_all()
    print(f"\n  Loaded {len(data)} forecast-observation pairs")
    print(f"  Models: {data['model'].nunique()}")
    print(f"  Cities: {data['city'].nunique()}")
    print(f"  Dates: {data['date'].nunique()}")

    # ── Global skill comparison ──
    print("\n" + "=" * 110)
    print("  GLOBAL SKILL COMPARISON")
    print("=" * 110)
    print(f"\n  {'Model':<20s} {'N':>6s} {'MAE':>6s} {'RMSE':>6s} {'Bias':>7s} {'MedAE':>6s} {'P90':>6s} {'P95':>6s}")
    print(f"  {'-'*65}")

    global_results = []
    for model in MODELS:
        r = compute_skill(data, model)
        if r:
            global_results.append(r)
            print(f"  {model:<20s} {r['n']:>6d} {r['mae']:>6.2f} {r['rmse']:>6.2f} "
                  f"{r['bias']:>+7.2f} {r['median_ae']:>6.2f} {r['p90_ae']:>6.2f} {r['p95_ae']:>6.2f}")

    # ── By season ──
    print(f"\n  BY SEASON:")
    for season in ["spring", "summer", "fall", "winter"]:
        print(f"\n  {season.upper()}")
        print(f"  {'Model':<20s} {'N':>6s} {'MAE':>6s} {'RMSE':>6s} {'Bias':>7s} {'P95':>6s}")
        print(f"  {'-'*55}")
        for model in MODELS:
            r = compute_skill(data, model, segment=season)
            if r:
                print(f"  {model:<20s} {r['n']:>6d} {r['mae']:>6.2f} {r['rmse']:>6.2f} "
                      f"{r['bias']:>+7.2f} {r['p95_ae']:>6.2f}")

    # ── By city ──
    print(f"\n  BY CITY (sorted by ECMWF MAE):")
    cities = sorted(data["city"].unique())

    city_results = []
    for city in cities:
        row = {"city": city}
        for model in MODELS:
            r = compute_skill(data, model, city=city)
            if r:
                row[f"{model}_mae"] = r["mae"]
                row[f"{model}_bias"] = r["bias"]
                row[f"{model}_rmse"] = r["rmse"]
                city_results.append(r)
        if f"ecmwf_ifs025_mae" in row:
            pass  # will sort below

    # Print city comparison table
    print(f"\n  {'City':<18s} {'ECMWF':>6s} {'ICON':>6s} {'GEM':>6s} | "
          f"{'ECMWF':>7s} {'ICON':>7s} {'GEM':>7s} | {'Best':>6s}")
    print(f"  {'':18s} {'MAE':>6s} {'MAE':>6s} {'MAE':>6s} | "
          f"{'Bias':>7s} {'Bias':>7s} {'Bias':>7s} |")
    print(f"  {'-'*85}")

    for city in cities:
        e = compute_skill(data, "ecmwf_ifs025", city=city)
        i = compute_skill(data, "icon_seamless", city=city)
        g = compute_skill(data, "gem_global", city=city)
        if not (e and i and g):
            continue

        maes = {"ECMWF": e["mae"], "ICON": i["mae"], "GEM": g["mae"]}
        best = min(maes, key=maes.get)

        print(f"  {city:<18s} {e['mae']:>6.2f} {i['mae']:>6.2f} {g['mae']:>6.2f} | "
              f"{e['bias']:>+7.2f} {i['bias']:>+7.2f} {g['bias']:>+7.2f} | {best:>6s}")

    # ── Diebold-Mariano tests ──
    print(f"\n  PAIRWISE DIEBOLD-MARIANO TESTS (H0: equal predictive accuracy)")
    print(f"  {'Comparison':<35s} {'N':>6s} {'MAE diff':>9s} {'DM stat':>8s} {'p-value':>8s} {'Better':>15s} {'Sig?':>5s}")
    print(f"  {'-'*90}")

    pairs = [
        ("ecmwf_ifs025", "icon_seamless"),
        ("ecmwf_ifs025", "gem_global"),
        ("icon_seamless", "gem_global"),
    ]
    dm_results = []
    for ma, mb in pairs:
        dm = diebold_mariano(data, ma, mb)
        if dm:
            dm_results.append(dm)
            sig = "***" if dm["p_value"] < 0.001 else "**" if dm["p_value"] < 0.01 else "*" if dm["p_value"] < 0.05 else ""
            print(f"  {ma} vs {mb:<15s} {dm['n_paired']:>6d} {dm['mean_diff_ae']:>+9.4f} "
                  f"{dm['dm_statistic']:>8.3f} {dm['p_value']:>8.4f} {dm['better_model']:>15s} {sig:>5s}")

    # Per-city DM (ECMWF vs ICON only, most interesting)
    print(f"\n  ECMWF vs ICON by city:")
    print(f"  {'City':<18s} {'N':>5s} {'MAE diff':>9s} {'DM':>7s} {'p':>7s} {'Better':>10s}")
    print(f"  {'-'*60}")
    for city in cities:
        dm = diebold_mariano(data, "ecmwf_ifs025", "icon_seamless", city=city)
        if dm:
            sig = "*" if dm["p_value"] < 0.05 else ""
            print(f"  {city:<18s} {dm['n_paired']:>5d} {dm['mean_diff_ae']:>+9.4f} "
                  f"{dm['dm_statistic']:>7.3f} {dm['p_value']:>7.4f} {dm['better_model'].split('_')[0]:>10s}{sig}")

    # ── Head-to-head win rate ──
    print(f"\n  HEAD-TO-HEAD WIN RATE (which model has lower |error| per day):")
    for ma, mb in pairs:
        a = data[data["model"] == ma][["city", "date", "abs_error"]]
        b = data[data["model"] == mb][["city", "date", "abs_error"]]
        m = a.merge(b, on=["city", "date"], suffixes=("_a", "_b"))
        a_wins = (m["abs_error_a"] < m["abs_error_b"]).sum()
        b_wins = (m["abs_error_b"] < m["abs_error_a"]).sum()
        ties = (m["abs_error_a"] == m["abs_error_b"]).sum()
        n = len(m)
        print(f"  {ma.split('_')[0]:>8s} vs {mb.split('_')[0]:<12s}: "
              f"{ma.split('_')[0]} wins {a_wins}/{n} ({a_wins/n*100:.1f}%), "
              f"{mb.split('_')[0]} wins {b_wins}/{n} ({b_wins/n*100:.1f}%), "
              f"ties {ties}")

    # Save all results
    all_results = {
        "global": global_results,
        "city": city_results,
        "diebold_mariano": dm_results,
    }
    out_path = ANALYTICS / "multimodel_skill_comparison.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Saved → {out_path}")

    print("\n" + "=" * 110)


if __name__ == "__main__":
    main()
