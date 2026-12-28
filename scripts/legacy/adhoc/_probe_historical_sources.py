#!/usr/bin/env python3
"""Probe historical ensemble data sources for GFS/ICON/GEM.

Checks:
1. dynamical.org — source of our ECMWF historical data. Do they have other models?
2. Open-Meteo Previous Runs — deterministic only, but how far back with premium vars?
3. NOAA GEFS (GFS ensemble) — AWS/Google Cloud archives
4. Open-Meteo free ensemble API — does it have longer history than premium?
"""
import os
import sys
import json
import time
from datetime import date, timedelta
import httpx

LAT, LON = 30.1975, -97.6664  # Austin
TZ = "America/Chicago"
DELAY = 2.0

# ═══════════════════════════════════════════════════════
#  1. DYNAMICAL.ORG — probe for available models
# ═══════════════════════════════════════════════════════

def probe_dynamical():
    """Probe dynamical.org API for available models and ensemble data."""
    print("\n  1. DYNAMICAL.ORG")
    print("  " + "-" * 70)

    # Try the known ECMWF endpoint pattern
    base_urls = [
        "https://api.dynamical.org/v1/ensemble",
        "https://api.dynamical.org/v1/forecast",
        "https://api.dynamical.org/v1",
        "https://dynamical.org/api/v1/ensemble",
    ]

    # Test dates
    test_dates = [date(2026, 3, 1), date(2025, 6, 1), date(2024, 6, 1)]

    # Try various model parameters
    models_to_try = [
        "ecmwf_ifs025",
        "gfs_ensemble",
        "gfs025",
        "gefs",
        "icon_ensemble",
        "icon_seamless",
        "gem_global",
        "gem_ensemble",
        "ncep_gefs",
    ]

    # First, try to discover the API
    for base in base_urls:
        try:
            r = httpx.get(base, timeout=10)
            print(f"    {base}: {r.status_code}")
            if r.status_code == 200:
                try:
                    d = r.json()
                    print(f"      Response: {json.dumps(d, indent=2)[:500]}")
                except Exception:
                    print(f"      Response (text): {r.text[:300]}")
        except Exception as e:
            print(f"    {base}: {str(e)[:80]}")
        time.sleep(0.5)

    # Try the ensemble endpoint with different model params
    print("\n  Probing dynamical.org with model variants...")
    for model in models_to_try:
        try:
            params = {
                "latitude": LAT, "longitude": LON,
                "hourly": "temperature_2m",
                "temperature_unit": "fahrenheit",
                "start_date": "2026-03-01",
                "end_date": "2026-03-01",
                "models": model,
            }
            r = httpx.get("https://api.dynamical.org/v1/ensemble",
                         params=params, timeout=15)
            if r.status_code == 200:
                d = r.json()
                hourly = d.get("hourly", {})
                members = [k for k in hourly.keys() if "member" in k]
                n_nonnull = 0
                if members:
                    vals = hourly[members[0]]
                    n_nonnull = sum(1 for v in vals if v is not None)
                print(f"    {model:<20s}: {r.status_code} | {len(members)} members, {n_nonnull} non-null")
            else:
                # Try to get error message
                try:
                    err = r.json()
                    print(f"    {model:<20s}: {r.status_code} | {json.dumps(err)[:100]}")
                except Exception:
                    print(f"    {model:<20s}: {r.status_code} | {r.text[:100]}")
        except Exception as e:
            print(f"    {model:<20s}: ERROR | {str(e)[:80]}")
        time.sleep(DELAY)


# ═══════════════════════════════════════════════════════
#  2. OPEN-METEO PREVIOUS RUNS — how far back, what vars?
# ═══════════════════════════════════════════════════════

def probe_previous_runs_detail():
    """Check Previous Runs API for all 4 models with multiple variables."""
    print("\n  2. OPEN-METEO PREVIOUS RUNS API (deterministic history)")
    print("  " + "-" * 70)

    API_KEY = os.environ.get("OPEN_METEO_API_KEY", "")
    base = "https://customer-previous-runs-api.open-meteo.com/v1/forecast"

    models = ["ecmwf_ifs025", "gfs025", "icon_seamless", "gem_global"]
    test_dates = [
        date(2026, 3, 15),
        date(2025, 12, 1),
        date(2025, 6, 1),
        date(2025, 1, 1),
        date(2024, 6, 1),
        date(2024, 1, 1),
    ]

    # First: what variables are available?
    print("\n  Variables check (ECMWF, Mar 15 2026):")
    vars_to_try = "temperature_2m,cape,cloud_cover,dew_point_2m,shortwave_radiation,wind_speed_10m,relative_humidity_2m,precipitation,surface_pressure"
    try:
        params = {
            "latitude": LAT, "longitude": LON,
            "hourly": vars_to_try,
            "temperature_unit": "fahrenheit",
            "start_date": "2026-03-15",
            "end_date": "2026-03-15",
            "models": "ecmwf_ifs025",
            "apikey": API_KEY,
        }
        r = httpx.get(base, params=params, timeout=30)
        r.raise_for_status()
        d = r.json()
        hourly = d.get("hourly", {})
        keys = [k for k in sorted(hourly.keys()) if k != "time"]
        print(f"    Keys returned: {keys}")
        for k in keys:
            vals = hourly[k]
            n_nn = sum(1 for v in vals if v is not None)
            print(f"      {k:<35s}: {n_nn}/{len(vals)} non-null")
    except Exception as e:
        print(f"    ERROR: {e}")

    time.sleep(DELAY)

    # Date range check per model
    print("\n  Date range check (deterministic mean only):")
    for model in models:
        print(f"\n    {model}:")
        for td in test_dates:
            time.sleep(DELAY)
            try:
                params = {
                    "latitude": LAT, "longitude": LON,
                    "hourly": "temperature_2m",
                    "temperature_unit": "fahrenheit",
                    "start_date": td.isoformat(),
                    "end_date": td.isoformat(),
                    "models": model,
                    "apikey": API_KEY,
                }
                r = httpx.get(base, params=params, timeout=30)
                if r.status_code == 200:
                    d = r.json()
                    hourly = d.get("hourly", {})
                    vals = hourly.get("temperature_2m", [])
                    n_nn = sum(1 for v in vals if v is not None)
                    has_data = "DATA" if n_nn > 0 else "EMPTY"
                    print(f"      {td}: {has_data} ({n_nn} non-null)")
                else:
                    print(f"      {td}: HTTP {r.status_code}")
            except Exception as e:
                print(f"      {td}: ERROR {str(e)[:60]}")


# ═══════════════════════════════════════════════════════
#  3. NOAA GEFS CLOUD ARCHIVES
# ═══════════════════════════════════════════════════════

def probe_noaa_gefs():
    """Check NOAA GEFS availability on AWS/Google Cloud."""
    print("\n  3. NOAA GEFS CLOUD ARCHIVES")
    print("  " + "-" * 70)

    # NOAA Open Data Dissemination (NODD) — GEFS on AWS
    # Bucket: noaa-gefs-pds (AWS) or gfs-ensemble-forecast-system (Google)
    urls_to_check = [
        # AWS GEFS archive — check if accessible
        "https://noaa-gefs-pds.s3.amazonaws.com/",
        # Google Cloud GEFS
        "https://storage.googleapis.com/gfs-ensemble-forecast-system/",
        # NOMADS — NCEP operational
        "https://nomads.ncep.noaa.gov/cgi-bin/filter_gefs_atmos_0p25s.pl",
    ]

    for url in urls_to_check:
        try:
            r = httpx.get(url, timeout=10, follow_redirects=True)
            print(f"    {url[:60]}: {r.status_code} ({len(r.content)} bytes)")
        except Exception as e:
            print(f"    {url[:60]}: {str(e)[:60]}")
        time.sleep(0.5)

    # Check NOAA GEFS S3 bucket listing for a recent date
    try:
        r = httpx.get(
            "https://noaa-gefs-pds.s3.amazonaws.com/",
            params={"list-type": "2", "prefix": "gefs.20260321/", "max-keys": "10"},
            timeout=15,
        )
        if r.status_code == 200:
            print(f"\n    GEFS S3 bucket (2026-03-21):")
            # Parse XML response
            import re
            keys = re.findall(r'<Key>(.*?)</Key>', r.text)
            for k in keys[:10]:
                print(f"      {k}")
            if not keys:
                print(f"      (no files found for this date)")
        else:
            print(f"    GEFS S3: HTTP {r.status_code}")
    except Exception as e:
        print(f"    GEFS S3 listing: {str(e)[:80]}")


# ═══════════════════════════════════════════════════════
#  4. CHECK DYNAMICAL.ORG DOCS / ROOT
# ═══════════════════════════════════════════════════════

def probe_dynamical_docs():
    """Try to find dynamical.org documentation or model listing."""
    print("\n  4. DYNAMICAL.ORG — documentation / model discovery")
    print("  " + "-" * 70)

    urls = [
        "https://dynamical.org",
        "https://api.dynamical.org",
        "https://docs.dynamical.org",
        "https://dynamical.org/docs",
        "https://dynamical.org/api",
    ]
    for url in urls:
        try:
            r = httpx.get(url, timeout=10, follow_redirects=True)
            print(f"    {url:<40s}: {r.status_code} | {r.headers.get('content-type', '?')[:30]}")
            if r.status_code == 200 and "json" in r.headers.get("content-type", ""):
                print(f"      {r.text[:300]}")
            elif r.status_code == 200 and "html" in r.headers.get("content-type", ""):
                # Look for model references
                import re
                models_found = re.findall(r'(gfs|gefs|icon|gem|ecmwf|ifs|ncep)', r.text.lower())
                if models_found:
                    print(f"      Models referenced: {set(models_found)}")
        except Exception as e:
            print(f"    {url:<40s}: {str(e)[:60]}")
        time.sleep(0.5)


def main():
    print("=" * 90)
    print("  HISTORICAL ENSEMBLE SOURCE PROBE")
    print("  Can we get GFS/ICON/GEM member-level history?")
    print("=" * 90)

    probe_dynamical()
    probe_dynamical_docs()
    probe_previous_runs_detail()
    probe_noaa_gefs()

    print("\n" + "=" * 90)
    print("  PROBE COMPLETE")
    print("=" * 90)


if __name__ == "__main__":
    main()
