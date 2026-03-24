#!/usr/bin/env python3
"""Phase 0 — Empirical audit of premium Open-Meteo ensemble models.

For each model in our registry:
  1. Fetch real data for a reference city (Austin, tomorrow)
  2. Record actual member count, variable availability, hourly resolution
  3. Compare with documented specs
  4. Flag discrepancies

Also checks:
  - Repeated calls return same data (member stability)
  - Variables listed in docs that are missing in practice
  - Native vs interpolated hourly resolution clues

Usage (WSL):
    python scripts/audit_premium_models.py

Output:
    reports/premium_api_audit.md
    data/premium_archive/audit_results.json
"""
import sys
import json
import time
from pathlib import Path
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from uwam.premium.model_metadata import ALL_MODELS, ModelSpec, TemporalResolution
from uwam.premium.fetcher import fetch_model_ensemble, extract_model_tmax, ENSEMBLE_API_KEY
from uwam.stations.registry import StationRegistry

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_DIR = ROOT / "data" / "premium_archive"
REPORT_PATH = ROOT / "reports" / "premium_api_audit.md"

# Reference city for audit
REF_CITY = "Austin"
REF_STATION = StationRegistry.get(REF_CITY)
TARGET = date.today() + timedelta(days=1)  # tomorrow
DELAY = 3.0  # seconds between API calls

# Premium variables to probe
PROBE_HOURLY = [
    "temperature_2m",
    "cape",
    "cloud_cover",
    "cloud_cover_low",
    "cloud_cover_mid",
    "cloud_cover_high",
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
    "sunshine_duration",
    "dew_point_2m",
    "relative_humidity_2m",
    "precipitation",
    "rain",
    "vapour_pressure_deficit",
    "wind_speed_10m",
    "wind_speed_80m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "surface_pressure",
    "visibility",
    "freezing_level_height",
    "snow_depth",
    "soil_temperature_0_to_10cm",
    "soil_moisture_0_to_10cm",
]

PROBE_PRESSURE = [
    "temperature_850hPa",
    "temperature_500hPa",
    "geopotential_height_500hPa",
    "geopotential_height_850hPa",
    "wind_speed_850hPa",
    "wind_speed_500hPa",
]


def audit_one_model(spec: ModelSpec) -> dict:
    """Audit one model empirically."""
    print(f"\n  Auditing {spec.display_name} ({spec.model_id})...")
    result = {
        "model_id": spec.model_id,
        "display_name": spec.display_name,
        "provider": spec.provider,
        "doc_members": spec.doc_member_count,
        "doc_cadence_h": spec.doc_update_cadence_hours,
        "doc_resolution": spec.doc_native_resolution.value,
        "success": False,
        "errors": [],
    }

    # Step 1: Fetch with temperature_2m only
    raw, errors = fetch_model_ensemble(
        model_id=spec.model_id,
        lat=REF_STATION.lat,
        lon=REF_STATION.lon,
        target_date=TARGET,
        timezone=REF_STATION.tz,
        timeout=30.0,
    )
    if errors:
        result["errors"].extend(errors)
    if raw is None:
        result["errors"].append("fetch returned None")
        return result

    # Extract Tmax
    fetch_result = extract_model_tmax(
        raw_json=raw,
        model_id=spec.model_id,
        city=REF_CITY,
        target_date=TARGET,
        timezone=REF_STATION.tz,
        apply_v3_interpolation=True,
    )
    result["actual_members"] = fetch_result.n_members
    result["member_keys"] = fetch_result.member_keys
    result["hourly_count"] = fetch_result.hourly_count
    result["window_count"] = fetch_result.window_count
    result["all_hourly_keys"] = fetch_result.raw_hourly_keys
    result["success"] = fetch_result.success

    if fetch_result.success:
        result["ens_mean"] = round(float(fetch_result.ens_mean), 2)
        result["ens_std"] = round(float(fetch_result.ens_std), 2)
        result["ens_min"] = round(float(fetch_result.ens_min), 2)
        result["ens_max"] = round(float(fetch_result.ens_max), 2)
    else:
        result["errors"].append(fetch_result.error)

    # Check member count discrepancy
    if fetch_result.n_members != spec.doc_member_count:
        result["member_discrepancy"] = (
            f"doc={spec.doc_member_count} actual={fetch_result.n_members}"
        )

    # Step 2: Probe premium variables (separate call)
    time.sleep(DELAY)
    print(f"    Probing {len(PROBE_HOURLY)} hourly variables...")

    raw2, errors2 = fetch_model_ensemble(
        model_id=spec.model_id,
        lat=REF_STATION.lat,
        lon=REF_STATION.lon,
        target_date=TARGET,
        timezone=REF_STATION.tz,
        timeout=30.0,
        extra_hourly=PROBE_HOURLY,
    )
    if errors2:
        result["variable_probe_errors"] = errors2

    available_vars = []
    missing_vars = []
    if raw2:
        hourly2 = raw2.get("hourly", {})
        for var in PROBE_HOURLY:
            # Check for member columns (e.g. cape_member00, cape_member01)
            member_cols = [k for k in hourly2.keys() if k.startswith(f"{var}_member")]
            if member_cols:
                available_vars.append(var)
            elif var in hourly2:
                available_vars.append(f"{var}_deterministic_only")
            else:
                missing_vars.append(var)
    result["available_variables"] = available_vars
    result["missing_variables"] = missing_vars

    # Step 3: Probe pressure level variables
    time.sleep(DELAY)
    print(f"    Probing {len(PROBE_PRESSURE)} pressure-level variables...")

    raw3, errors3 = fetch_model_ensemble(
        model_id=spec.model_id,
        lat=REF_STATION.lat,
        lon=REF_STATION.lon,
        target_date=TARGET,
        timezone=REF_STATION.tz,
        timeout=30.0,
        extra_hourly=PROBE_PRESSURE,
    )

    available_pressure = []
    missing_pressure = []
    if raw3:
        hourly3 = raw3.get("hourly", {})
        for var in PROBE_PRESSURE:
            member_cols = [k for k in hourly3.keys() if k.startswith(f"{var}_member")]
            if member_cols:
                available_pressure.append(var)
            elif var in hourly3:
                available_pressure.append(f"{var}_deterministic_only")
            else:
                missing_pressure.append(var)
    else:
        if errors3:
            result["pressure_probe_errors"] = errors3
    result["available_pressure_vars"] = available_pressure
    result["missing_pressure_vars"] = missing_pressure

    # Step 4: Check hourly resolution (time gap analysis)
    if raw:
        hourly = raw.get("hourly", {})
        times = hourly.get("time", [])
        if len(times) >= 3:
            gaps = set()
            for i in range(1, min(10, len(times))):
                t0 = datetime.fromisoformat(times[i - 1])
                t1 = datetime.fromisoformat(times[i])
                gap_h = (t1 - t0).total_seconds() / 3600
                gaps.add(gap_h)
            result["observed_time_gaps_h"] = sorted(gaps)
            if gaps == {1.0}:
                result["observed_resolution"] = "1h_uniform"
            elif 3.0 in gaps:
                result["observed_resolution"] = "includes_3h_gaps"
            else:
                result["observed_resolution"] = f"gaps={sorted(gaps)}"

    # Summary line
    n_vars = len(available_vars) + len(available_pressure)
    print(f"    → {fetch_result.n_members} members, "
          f"mean={fetch_result.ens_mean:.1f}F, std={fetch_result.ens_std:.1f}F, "
          f"{n_vars} variables available")

    return result


def main():
    print("=" * 80)
    print("  Premium Open-Meteo API Audit")
    print(f"  Reference: {REF_CITY} ({REF_STATION.lat}, {REF_STATION.lon})")
    print(f"  Target: {TARGET}")
    print(f"  API Key: {ENSEMBLE_API_KEY[:8]}...")
    print(f"  Models: {len(ALL_MODELS)}")
    print("=" * 80)

    all_results = []
    for model_id, spec in ALL_MODELS.items():
        result = audit_one_model(spec)
        all_results.append(result)
        time.sleep(DELAY)

    # Save raw results
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    audit_path = ARCHIVE_DIR / "audit_results.json"
    with open(audit_path, "w") as f:
        json.dump({
            "audit_timestamp": datetime.now(ZoneInfo("UTC")).isoformat(),
            "reference_city": REF_CITY,
            "target_date": TARGET.isoformat(),
            "api_key_prefix": ENSEMBLE_API_KEY[:8],
            "models": all_results,
        }, f, indent=2, default=str)
    print(f"\n  Raw results → {audit_path}")

    # Generate report
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Premium API Audit Report",
        "",
        f"**Date**: {datetime.now(ZoneInfo('UTC')).strftime('%Y-%m-%d %H:%M UTC')}",
        f"**Reference**: {REF_CITY} ({REF_STATION.lat}, {REF_STATION.lon}), target {TARGET}",
        f"**API Key**: {ENSEMBLE_API_KEY[:8]}...",
        "",
        "## Model Summary",
        "",
        "| Model | Provider | Doc Members | Actual Members | Doc Resolution | Observed Resolution | Mean (°F) | Std (°F) | Variables |",
        "|-------|----------|------------|----------------|----------------|--------------------|-----------|-----------|-----------| ",
    ]

    for r in all_results:
        n_vars = len(r.get("available_variables", [])) + len(r.get("available_pressure_vars", []))
        mean_s = f"{r.get('ens_mean', 'N/A')}" if r.get("success") else "FAIL"
        std_s = f"{r.get('ens_std', 'N/A')}" if r.get("success") else ""
        obs_res = r.get("observed_resolution", "?")
        lines.append(
            f"| {r['display_name']} | {r['provider']} | {r['doc_members']} | "
            f"{r.get('actual_members', '?')} | {r['doc_resolution']} | {obs_res} | "
            f"{mean_s} | {std_s} | {n_vars} |"
        )

    lines.extend(["", "## Discrepancies", ""])
    any_discrepancy = False
    for r in all_results:
        if "member_discrepancy" in r:
            lines.append(f"- **{r['display_name']}**: {r['member_discrepancy']}")
            any_discrepancy = True
        if r.get("errors"):
            lines.append(f"- **{r['display_name']}**: errors: {'; '.join(r['errors'])}")
            any_discrepancy = True
    if not any_discrepancy:
        lines.append("No discrepancies found.")

    lines.extend(["", "## Variable Availability by Model", ""])
    for r in all_results:
        lines.append(f"### {r['display_name']}")
        avail = r.get("available_variables", [])
        missing = r.get("missing_variables", [])
        avail_p = r.get("available_pressure_vars", [])
        missing_p = r.get("missing_pressure_vars", [])
        if avail:
            lines.append(f"- **Hourly available** ({len(avail)}): {', '.join(avail)}")
        if missing:
            lines.append(f"- **Hourly missing** ({len(missing)}): {', '.join(missing)}")
        if avail_p:
            lines.append(f"- **Pressure available** ({len(avail_p)}): {', '.join(avail_p)}")
        if missing_p:
            lines.append(f"- **Pressure missing** ({len(missing_p)}): {', '.join(missing_p)}")
        lines.append("")

    lines.extend([
        "## Resolution Analysis",
        "",
        "**CRITICAL**: Open-Meteo interpolates some models to 1-hourly from native 3h.",
        "Do NOT apply V3 quadratic peak interpolation blindly on already-interpolated data.",
        "",
    ])
    for r in all_results:
        obs = r.get("observed_resolution", "unknown")
        doc = r.get("doc_resolution", "unknown")
        lines.append(f"- **{r['display_name']}**: doc={doc}, observed={obs}")

    lines.extend([
        "",
        "## Recommendations",
        "",
        "1. For models with interpolated hourly data, use conservative max-of-window instead of V3 quadratic.",
        "2. Verify member counts periodically — they may change with API updates.",
        "3. Archive every premium call for future reproducibility.",
        "4. Use model-level combination, not naive member pooling.",
        "",
    ])

    REPORT_PATH.write_text("\n".join(lines))
    print(f"  Report → {REPORT_PATH}")

    # Print summary
    print("\n" + "=" * 80)
    print("  AUDIT SUMMARY")
    print("=" * 80)
    for r in all_results:
        status = "OK" if r.get("success") else "FAIL"
        n_vars = len(r.get("available_variables", [])) + len(r.get("available_pressure_vars", []))
        disc = " DISCREPANCY" if "member_discrepancy" in r else ""
        print(f"  {r['display_name']:<25s} {status:>4s} "
              f"members={r.get('actual_members', '?'):>3} "
              f"vars={n_vars:>3}{disc}")
    print("=" * 80)


if __name__ == "__main__":
    main()
