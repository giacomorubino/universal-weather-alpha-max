"""V3 Tmax extraction from ensemble members with quadratic interpolation.

For live use: fetches hourly ensemble, applies settlement window,
computes per-member daily max with quadratic peak recovery.
"""
from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import httpx
import numpy as np

from uwam.config.env import open_meteo_api_key
from uwam.contracts.settlement_window import settlement_window_hours_utc
from uwam.features.tmax_interpolation import quadratic_interp_peak

logger = logging.getLogger(__name__)

ENSEMBLE_API = "https://customer-ensemble-api.open-meteo.com/v1/ensemble"
ENSEMBLE_API_KEY = open_meteo_api_key()


def extract_member_tmax_v3(
    lat: float,
    lon: float,
    target_date: date,
    timezone: str,
    model: str = "ecmwf_ifs025",
    timeout: float = 20.0,
) -> np.ndarray | None:
    """Fetch hourly ensemble and extract V3 interpolated daily max per member.

    This is the full V3 pipeline for live use:
    1. Fetch hourly temperature_2m for all members
    2. Select the settlement window (local calendar day)
    3. For each member, apply quadratic peak interpolation
    4. Return array of (51,) interpolated daily max values in °F

    Returns None on failure.
    """
    try:
        # Fetch 3 days centered on target for settlement window coverage
        start = (target_date - timedelta(days=1)).isoformat()
        end = (target_date + timedelta(days=1)).isoformat()

        params = {
                "latitude": lat,
                "longitude": lon,
                "hourly": "temperature_2m",
                "temperature_unit": "fahrenheit",
                "start_date": start,
                "end_date": end,
                "models": model,
                "timezone": timezone,
        }
        if ENSEMBLE_API_KEY:
            params["apikey"] = ENSEMBLE_API_KEY

        r = httpx.get(ENSEMBLE_API, params=params, timeout=timeout)
        r.raise_for_status()
        data = r.json()

        hourly = data.get("hourly", {})
        times = hourly.get("time", [])
        if not times:
            return None

        # Parse times
        local_tz = ZoneInfo(timezone)
        hours = []
        for t in times:
            dt = datetime.fromisoformat(t).replace(tzinfo=local_tz)
            hours.append(dt)

        # Find settlement window indices using LST midnight-to-midnight
        # (NOT clock midnight — they differ by 1 hour during DST)
        sw_start_utc, sw_end_utc = settlement_window_hours_utc(timezone, target_date)

        # Convert hours to UTC for comparison
        window_mask = []
        for h in hours:
            h_utc = h.astimezone(ZoneInfo("UTC"))
            window_mask.append(sw_start_utc <= h_utc < sw_end_utc)
        window_indices = [i for i, m in enumerate(window_mask) if m]

        if not window_indices:
            logger.warning("No hours in settlement window for %s", target_date)
            return None

        window_hours = np.array([i for i in range(len(window_indices))], dtype=float)

        # Extract member columns
        member_keys = sorted([k for k in hourly.keys()
                              if "member" in k and k != "time"])

        if not member_keys:
            return None

        members_tmax = []
        for mk in member_keys:
            vals = hourly[mk]
            member_window = np.array([vals[i] if vals[i] is not None else np.nan
                                       for i in window_indices], dtype=float)

            if np.all(np.isnan(member_window)):
                members_tmax.append(np.nan)
                continue

            interp_max, raw_max, _ = quadratic_interp_peak(window_hours, member_window)
            members_tmax.append(interp_max)

        result = np.array(members_tmax, dtype=float)
        valid = result[np.isfinite(result)]

        if len(valid) < 10:
            logger.warning("Too few valid members (%d) for %s", len(valid), target_date)
            return None

        logger.info("V3 Tmax for %s: %d members, mean=%.1f°F",
                     target_date, len(valid), np.mean(valid))
        return result

    except Exception as e:
        logger.error("V3 Tmax extraction failed: %s", e)
        return None
