#!/usr/bin/env python3
"""Phase 4.5 — Model skill, explanatory power, and weight estimation study.

Runs all Phase 4.5 analyses that are executable with current data:
  4.5A: ECMWF deterministic forecast skill (MAE, RMSE, bias by city/season)
  4.5B: ECMWF geometry explanatory power (frac_in vs settlement)
  4.5D partial: ECMWF-only baseline replay for future comparison
  4.5E partial: Walk-forward threshold sweep on ECMWF
  4.5H: Forensic checks on mixture math

Multi-model analyses (4.5C, 4.5F, 4.5G) require accumulated archive data
and will run once ~20+ dates of 4-model data are collected.

Usage (WSL):
    python scripts/run_phase45.py
"""
import sys
import json
import time
from pathlib import Path
from datetime import date

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from uwam.premium.skill_study import (
    load_ensemble_and_obs,
    load_settled_markets,
    run_skill_study,
    compute_geometry_alpha,
    SkillMetrics,
)
from uwam.features.geometry import compute_geometry_features
from uwam.contracts.semantics import kalshi_entry_fee

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
ANALYTICS = ROOT / "data" / "analytics"
REPORTS.mkdir(parents=True, exist_ok=True)
ANALYTICS.mkdir(parents=True, exist_ok=True)

FEE_RATE = 0.07
THRESHOLDS = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]


def run_45a(data: pd.DataFrame):
    """Phase 4.5A: Deterministic forecast skill."""
    print("\n" + "=" * 100)
    print("  PHASE 4.5A — ECMWF DETERMINISTIC FORECAST SKILL")
    print("=" * 100)

    results = run_skill_study(data, model_name="ecmwf_ifs025")

    # Save raw results
    skill_path = ANALYTICS / "ecmwf_skill_metrics.json"
    with open(skill_path, "w") as f:
        json.dump([r.to_dict() for r in results], f, indent=2)
    print(f"  Saved {len(results)} skill metrics → {skill_path}")

    # Print global summary
    global_all = [r for r in results if r.city == "ALL" and r.segment == "all"]
    if global_all:
        g = global_all[0]
        print(f"\n  GLOBAL (n={g.n}):")
        print(f"    MAE:     {g.mae:.2f}°F")
        print(f"    RMSE:    {g.rmse:.2f}°F")
        print(f"    Bias:    {g.bias:+.2f}°F")
        print(f"    MedAE:   {g.median_ae:.2f}°F")
        print(f"    P90:     {g.p90_ae:.2f}°F")
        print(f"    P95:     {g.p95_ae:.2f}°F")
        print(f"    P99:     {g.p99_ae:.2f}°F")

    # Print by season
    print(f"\n  BY SEASON:")
    print(f"  {'Season':<10s} {'N':>6s} {'MAE':>6s} {'RMSE':>6s} {'Bias':>7s} {'P90':>6s} {'P95':>6s}")
    print(f"  {'-'*50}")
    for season in ["spring", "summer", "fall", "winter"]:
        s = [r for r in results if r.city == "ALL" and r.segment == season]
        if s:
            r = s[0]
            print(f"  {season:<10s} {r.n:>6d} {r.mae:>6.2f} {r.rmse:>6.2f} {r.bias:>+7.2f} "
                  f"{r.p90_ae:>6.2f} {r.p95_ae:>6.2f}")

    # Print by city
    print(f"\n  BY CITY:")
    print(f"  {'City':<18s} {'N':>5s} {'MAE':>6s} {'RMSE':>6s} {'Bias':>7s} {'MedAE':>6s} {'P95':>6s}")
    print(f"  {'-'*55}")
    city_results = sorted(
        [r for r in results if r.city != "ALL" and r.segment == "all"],
        key=lambda x: x.mae,
    )
    for r in city_results:
        print(f"  {r.city:<18s} {r.n:>5d} {r.mae:>6.2f} {r.rmse:>6.2f} {r.bias:>+7.2f} "
              f"{r.median_ae:>6.2f} {r.p95_ae:>6.2f}")

    return results


def run_45b(data: pd.DataFrame, markets: pd.DataFrame):
    """Phase 4.5B: Geometry explanatory power."""
    print("\n" + "=" * 100)
    print("  PHASE 4.5B — ECMWF GEOMETRY EXPLANATORY POWER")
    print("=" * 100)

    # Global
    global_result = compute_geometry_alpha(data, markets, city="ALL")
    results = []
    if global_result:
        results.append(global_result)
        print(f"\n  GLOBAL (n={global_result.n_contracts} B-contracts):")
        print(f"    frac_in rank IC:  {global_result.frac_in_rank_ic:.4f}")
        print(f"    YES rate:         {global_result.overall_yes_rate:.3f}")
        print(f"    Hit rate @0.55:   {global_result.frac_in_hit_rate_055:.3f} (n={global_result.n_above_055})")
        print(f"    Hit rate @0.50:   {global_result.frac_in_hit_rate_050:.3f} (n={global_result.n_above_050})")
        print(f"    Hit rate @0.40:   {global_result.frac_in_hit_rate_040:.3f} (n={global_result.n_above_040})")
        print(f"    EV/trade @0.55:   ${global_result.ev_per_trade_055:+.4f}")
        print(f"    EV/trade @0.50:   ${global_result.ev_per_trade_050:+.4f}")
        print(f"    EV/trade @0.40:   ${global_result.ev_per_trade_040:+.4f}")

    # By city
    print(f"\n  BY CITY:")
    print(f"  {'City':<18s} {'N':>5s} {'IC':>7s} {'YES%':>6s} "
          f"{'HR@.55':>7s} {'n@.55':>6s} {'EV@.55':>8s} {'HR@.50':>7s} {'n@.50':>6s}")
    print(f"  {'-'*80}")

    cities = sorted(data["city"].unique())
    for city in cities:
        r = compute_geometry_alpha(data, markets, city=city)
        if r:
            results.append(r)
            print(f"  {city:<18s} {r.n_contracts:>5d} {r.frac_in_rank_ic:>+7.4f} "
                  f"{r.overall_yes_rate:>6.3f} "
                  f"{r.frac_in_hit_rate_055:>7.3f} {r.n_above_055:>6d} "
                  f"${r.ev_per_trade_055:>+7.4f} "
                  f"{r.frac_in_hit_rate_050:>7.3f} {r.n_above_050:>6d}")

    # Save
    alpha_path = ANALYTICS / "ecmwf_geometry_alpha.json"
    with open(alpha_path, "w") as f:
        json.dump([r.to_dict() for r in results], f, indent=2)
    print(f"\n  Saved {len(results)} alpha results → {alpha_path}")

    return results


def run_45e(data: pd.DataFrame, markets: pd.DataFrame):
    """Phase 4.5E: Walk-forward threshold sweep on ECMWF frac_in."""
    print("\n" + "=" * 100)
    print("  PHASE 4.5E — WALK-FORWARD THRESHOLD SWEEP (ECMWF frac_in)")
    print("=" * 100)

    # Join data
    mkt = markets[markets["market_type"] == "B"].copy()
    ens = data.copy()
    ens["join_date"] = ens["date"].dt.date
    mkt["join_date"] = mkt["event_date"].dt.date

    m_cols = [c for c in ens.columns if c.startswith("m") and c[1:].isdigit()]
    ens_slim = ens[["city", "join_date"] + m_cols].drop_duplicates(subset=["city", "join_date"])
    merged = mkt.merge(ens_slim, on=["city", "join_date"], how="inner")

    # Compute frac_in
    print(f"  Computing frac_in for {len(merged)} contracts...")
    frac_ins = []
    for _, row in merged.iterrows():
        members = np.array([row[c] for c in m_cols], dtype=float)
        features = compute_geometry_features(
            members, row["threshold_low"], row["threshold_high"],
            row["market_type"], is_lower_tail=False,
        )
        frac_ins.append(features.frac_in if features else np.nan)
    merged["frac_in"] = frac_ins
    merged = merged.dropna(subset=["frac_in", "settlement", "snapshot_yes_price"])

    # Sort by date for walk-forward
    merged = merged.sort_values("join_date")
    dates = sorted(merged["join_date"].unique())
    print(f"  {len(merged)} contracts over {len(dates)} dates")
    print(f"  Date range: {dates[0]} to {dates[-1]}")

    # Walk-forward: train on first 60%, test on last 40%
    split_idx = int(len(dates) * 0.6)
    train_dates = set(dates[:split_idx])
    test_dates = set(dates[split_idx:])
    train = merged[merged["join_date"].isin(train_dates)]
    test = merged[merged["join_date"].isin(test_dates)]

    print(f"  Train: {len(train)} contracts ({len(train_dates)} dates)")
    print(f"  Test:  {len(test)} contracts ({len(test_dates)} dates)")

    # Threshold sweep
    print(f"\n  THRESHOLD SWEEP (train → select, test → evaluate):")
    print(f"  {'Thresh':>7s} {'N_trn':>6s} {'HR_trn':>7s} {'EV_trn':>8s} "
          f"{'N_tst':>6s} {'HR_tst':>7s} {'EV_tst':>8s} {'PnL_tst':>9s}")
    print(f"  {'-'*70}")

    sweep_results = []
    for thresh in THRESHOLDS:
        # Train
        trn_mask = train["frac_in"] >= thresh
        n_trn = int(trn_mask.sum())
        if n_trn > 0:
            trn_settled = train.loc[trn_mask, "settlement"].values
            trn_hr = float(np.mean(trn_settled == 0.0))
            trn_no_prices = 1.0 - train.loc[trn_mask, "snapshot_yes_price"].values
            trn_pnl = np.where(trn_settled == 0.0, 1.0 - trn_no_prices, -trn_no_prices)
            trn_fees = np.array([
                kalshi_entry_fee(1, int(round(yp * 100)), FEE_RATE)
                for yp in train.loc[trn_mask, "snapshot_yes_price"].values
            ])
            trn_ev = float(np.mean(trn_pnl - trn_fees))
        else:
            trn_hr, trn_ev = 0.0, 0.0

        # Test
        tst_mask = test["frac_in"] >= thresh
        n_tst = int(tst_mask.sum())
        if n_tst > 0:
            tst_settled = test.loc[tst_mask, "settlement"].values
            tst_hr = float(np.mean(tst_settled == 0.0))
            tst_no_prices = 1.0 - test.loc[tst_mask, "snapshot_yes_price"].values
            tst_pnl = np.where(tst_settled == 0.0, 1.0 - tst_no_prices, -tst_no_prices)
            tst_fees = np.array([
                kalshi_entry_fee(1, int(round(yp * 100)), FEE_RATE)
                for yp in test.loc[tst_mask, "snapshot_yes_price"].values
            ])
            tst_ev = float(np.mean(tst_pnl - tst_fees))
            tst_total = float(np.sum(tst_pnl - tst_fees))
        else:
            tst_hr, tst_ev, tst_total = 0.0, 0.0, 0.0

        print(f"  {thresh:>7.2f} {n_trn:>6d} {trn_hr:>7.3f} ${trn_ev:>+7.4f} "
              f"{n_tst:>6d} {tst_hr:>7.3f} ${tst_ev:>+7.4f} ${tst_total:>+8.2f}")

        sweep_results.append({
            "threshold": thresh,
            "n_train": n_trn, "hr_train": round(trn_hr, 4), "ev_train": round(trn_ev, 5),
            "n_test": n_tst, "hr_test": round(tst_hr, 4), "ev_test": round(tst_ev, 5),
            "pnl_test": round(tst_total, 2),
        })

    # Best threshold on train
    best_train = max(
        [r for r in sweep_results if r["n_train"] >= 20],
        key=lambda r: r["ev_train"],
        default=None,
    )
    if best_train:
        print(f"\n  Best train threshold: {best_train['threshold']:.2f} "
              f"(EV=${best_train['ev_train']:+.4f})")
        tst = [r for r in sweep_results if r["threshold"] == best_train["threshold"]][0]
        print(f"  OOS performance: HR={tst['hr_test']:.3f} EV=${tst['ev_test']:+.4f} "
              f"PnL=${tst['pnl_test']:+.2f} (n={tst['n_test']})")

    # Save
    sweep_path = ANALYTICS / "ecmwf_threshold_sweep.json"
    with open(sweep_path, "w") as f:
        json.dump({
            "model": "ecmwf_ifs025",
            "n_total": len(merged),
            "n_dates": len(dates),
            "train_dates": len(train_dates),
            "test_dates": len(test_dates),
            "best_train_threshold": best_train["threshold"] if best_train else None,
            "sweeps": sweep_results,
        }, f, indent=2)
    print(f"  Saved → {sweep_path}")

    return sweep_results


def run_45h():
    """Phase 4.5H: Forensic checks on mixture math."""
    print("\n" + "=" * 100)
    print("  PHASE 4.5H — FORENSIC CHECKS")
    print("=" * 100)

    checks = []

    # Check 1: Mixture formula verification
    from uwam.premium.mixture import compute_mixture_price, MixtureWeights
    from uwam.premium.fetcher import ModelFetchResult, MultiModelResult

    # Synthetic test: known frac_ins
    def _make(mid, members):
        arr = np.array(members, dtype=float)
        return ModelFetchResult(
            model_id=mid, city="Test", target_date="2026-01-01",
            fetch_ts_utc="2026-01-01T00:00:00+00:00", success=True,
            member_tmax=arr, n_members=len(members),
            ens_mean=float(np.mean(arr)), ens_std=float(np.std(arr)),
            ens_min=float(np.min(arr)), ens_max=float(np.max(arr)),
        )

    m1 = _make("ecmwf_ifs025", [90.0] * 50)  # all inside [88,92] → frac_in≈1.0
    m2 = _make("gfs025", [100.0] * 30)         # all outside → frac_in≈0.0
    multi = MultiModelResult(
        city="Test", target_date="2026-01-01",
        fetch_ts_utc="2026-01-01T00:00:00+00:00",
        results={"ecmwf_ifs025": m1, "gfs025": m2},
    )

    w = MixtureWeights(weights={"ecmwf_ifs025": 0.6, "gfs025": 0.4})
    result = compute_mixture_price(multi, "TEST-B90", 88.0, 92.0, weights=w)

    expected_mix = 0.6 * 1.0 + 0.4 * 0.0  # = 0.6
    actual_mix = result.frac_in_mixture
    check1 = abs(actual_mix - expected_mix) < 0.05
    checks.append(("mixture_formula", check1,
                    f"expected={expected_mix:.3f} actual={actual_mix:.3f}"))
    print(f"  [{'PASS' if check1 else 'FAIL'}] Mixture formula: "
          f"expected={expected_mix:.3f}, got={actual_mix:.3f}")

    # Check 2: Weights normalize correctly
    w2 = MixtureWeights(weights={"a": 3.0, "b": 7.0})
    check2 = abs(sum(w2.weights.values()) - 1.0) < 1e-10
    checks.append(("weight_normalization", check2,
                    f"sum={sum(w2.weights.values()):.10f}"))
    print(f"  [{'PASS' if check2 else 'FAIL'}] Weight normalization: sum={sum(w2.weights.values()):.10f}")

    # Check 3: No member count contamination in equal weights
    w3 = MixtureWeights(weights={"ecmwf_ifs025": 1.0, "gfs025": 1.0})
    r3 = compute_mixture_price(multi, "TEST-B90", 88.0, 92.0, weights=w3)
    check3 = abs(r3.frac_in_mixture - 0.5) < 0.05  # should be 0.5, not 50/80=0.625
    checks.append(("no_member_count_contamination", check3,
                    f"mixture={r3.frac_in_mixture:.3f} (should be ~0.5, not 0.625)"))
    print(f"  [{'PASS' if check3 else 'FAIL'}] No member-count contamination: "
          f"mixture={r3.frac_in_mixture:.3f} (expected ~0.5)")

    # Check 4: Sign convention — positive edge means profitable
    r4 = compute_mixture_price(
        multi, "TEST-B90", 88.0, 92.0,
        no_price=0.30,  # cheap NO
    )
    # p_no_mix ≈ 0.5, no_price = 0.30 → edge should be +0.20
    check4 = r4.mixture_edge_no is not None and r4.mixture_edge_no > 0
    checks.append(("edge_sign_convention", check4,
                    f"edge={r4.mixture_edge_no:.3f} (should be >0 for cheap NO)"))
    print(f"  [{'PASS' if check4 else 'FAIL'}] Edge sign: "
          f"edge={r4.mixture_edge_no:.3f} (p_no={r4.p_no_mixture:.3f}, price=0.30)")

    # Check 5: Disagreement gate tiering
    from uwam.premium.disagreement import compute_disagreement, should_veto_trade
    # Tier 2 only (frac_in dispersion) should NOT veto
    m_tight = _make("a", [89.5, 90.0, 90.5] * 10)  # tight, high frac_in
    m_wide = _make("b", [86, 88, 90, 92, 94] * 6)   # wide, lower frac_in
    multi5 = MultiModelResult(
        city="Test", target_date="2026-01-01",
        fetch_ts_utc="2026-01-01T00:00:00+00:00",
        results={"a": m_tight, "b": m_wide},
    )
    metrics5 = compute_disagreement(multi5, "TEST-B90", 88.0, 92.0,
                                     mean_gate_threshold=4.0, R_gate_threshold=1.5)
    veto5, reason5 = should_veto_trade(metrics5)
    check5 = not veto5 and "caution" in reason5
    checks.append(("tier2_no_standalone_veto", check5,
                    f"veto={veto5}, reason={reason5}"))
    print(f"  [{'PASS' if check5 else 'FAIL'}] Tier 2 no standalone veto: "
          f"veto={veto5}, reason={reason5[:60]}")

    # Summary
    n_pass = sum(1 for _, ok, _ in checks if ok)
    n_total = len(checks)
    print(f"\n  FORENSIC CHECKS: {n_pass}/{n_total} passed")

    checks_path = ANALYTICS / "forensic_checks.json"
    with open(checks_path, "w") as f:
        json.dump([{"name": n, "passed": p, "detail": d} for n, p, d in checks], f, indent=2)

    return checks


def generate_report(skill_results, alpha_results, sweep_results, checks):
    """Generate Phase 4.5 report."""
    lines = [
        "# Phase 4.5 — Model Skill & Explanatory Power Study",
        "",
        f"**Date**: {date.today().isoformat()}",
        f"**Model**: ECMWF IFS025 (only model with historical data)",
        f"**Data**: 707 dates × 17 cities, B-contracts only",
        "",
        "## Limitations",
        "",
        "- Only ECMWF has historical ensemble data (707 dates from 2024-04-01)",
        "- GFS/ICON/GEM multi-model comparison requires accumulated archive (~20+ dates)",
        "- Premium variables (CAPE, cloud, etc.) also require archive accumulation",
        "- Phases 4.5C, 4.5F, 4.5G are infrastructure-ready but data-blocked",
        "",
    ]

    # 4.5A section
    lines.extend(["## 4.5A: ECMWF Deterministic Forecast Skill", ""])
    global_all = [r for r in skill_results if r.city == "ALL" and r.segment == "all"]
    if global_all:
        g = global_all[0]
        lines.extend([
            f"**Global** (n={g.n}):",
            f"- MAE: {g.mae:.2f}°F | RMSE: {g.rmse:.2f}°F | Bias: {g.bias:+.2f}°F",
            f"- Median AE: {g.median_ae:.2f}°F | P95: {g.p95_ae:.2f}°F | P99: {g.p99_ae:.2f}°F",
            "",
        ])

    lines.append("### By City (sorted by MAE)")
    lines.append("")
    lines.append("| City | N | MAE | RMSE | Bias | P95 |")
    lines.append("|------|--:|----:|-----:|-----:|----:|")
    city_results = sorted(
        [r for r in skill_results if r.city != "ALL" and r.segment == "all"],
        key=lambda x: x.mae,
    )
    for r in city_results:
        lines.append(f"| {r.city} | {r.n} | {r.mae:.2f} | {r.rmse:.2f} | {r.bias:+.2f} | {r.p95_ae:.2f} |")
    lines.append("")

    # 4.5B section
    lines.extend(["## 4.5B: Geometry Explanatory Power", ""])
    global_alpha = [r for r in alpha_results if r.city == "ALL"]
    if global_alpha:
        g = global_alpha[0]
        lines.extend([
            f"**Global** (n={g.n_contracts} B-contracts):",
            f"- Rank IC (frac_in vs settlement): {g.frac_in_rank_ic:.4f}",
            f"- Overall YES rate: {g.overall_yes_rate:.3f}",
            f"- Hit rate @0.55: {g.frac_in_hit_rate_055:.3f} (n={g.n_above_055})",
            f"- Hit rate @0.50: {g.frac_in_hit_rate_050:.3f} (n={g.n_above_050})",
            f"- EV/trade @0.55: ${g.ev_per_trade_055:+.4f}",
            f"- EV/trade @0.50: ${g.ev_per_trade_050:+.4f}",
            "",
        ])

    # 4.5E section
    lines.extend(["## 4.5E: Walk-Forward Threshold Sweep", ""])
    lines.append("| Threshold | N_train | HR_train | EV_train | N_test | HR_test | EV_test | PnL_test |")
    lines.append("|:---------:|--------:|---------:|---------:|-------:|--------:|--------:|---------:|")
    for r in sweep_results:
        lines.append(
            f"| {r['threshold']:.2f} | {r['n_train']} | {r['hr_train']:.3f} | "
            f"${r['ev_train']:+.4f} | {r['n_test']} | {r['hr_test']:.3f} | "
            f"${r['ev_test']:+.4f} | ${r['pnl_test']:+.2f} |"
        )
    lines.append("")

    # 4.5H section
    lines.extend(["## 4.5H: Forensic Checks", ""])
    for name, passed, detail in checks:
        status = "PASS" if passed else "FAIL"
        lines.append(f"- **[{status}]** {name}: {detail}")
    lines.append("")

    # Write
    report_path = REPORTS / "phase45_skill_study.md"
    report_path.write_text("\n".join(lines))
    print(f"\n  Report → {report_path}")


def main():
    t0 = time.time()
    print("=" * 100)
    print("  PHASE 4.5 — MODEL SKILL & EXPLANATORY POWER STUDY")
    print("  ECMWF IFS025 only (multi-model requires accumulated archive)")
    print("=" * 100)

    # Load data
    print("\n  Loading ECMWF ensemble data...")
    data = load_ensemble_and_obs(use_raw=True)
    print(f"  Loaded {len(data)} city-date rows, {data['city'].nunique()} cities")
    print(f"  Date range: {data['date'].min().date()} to {data['date'].max().date()}")

    print("\n  Loading settled markets...")
    markets = load_settled_markets()
    print(f"  Loaded {len(markets)} settled markets")

    # Run analyses
    skill_results = run_45a(data)
    alpha_results = run_45b(data, markets)
    sweep_results = run_45e(data, markets)
    checks = run_45h()

    # Generate report
    generate_report(skill_results, alpha_results, sweep_results, checks)

    elapsed = time.time() - t0
    print(f"\n  Phase 4.5 complete in {elapsed:.0f}s")
    print("=" * 100)


if __name__ == "__main__":
    main()
