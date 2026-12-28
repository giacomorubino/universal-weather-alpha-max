"""Fetch live ECMWF 51-member ensemble from Open-Meteo.

Uses the same API as predmarket but isolated for this strategy.
Returns raw member daily max temperatures in °F.
"""
from __future__ import annotations

import logging
from datetime import date

import httpx
import numpy as np

from uwam.config.env import open_meteo_api_key

logger = logging.getLogger(__name__)

# Use premium endpoint — free endpoint is rate-limited
ENSEMBLE_API = "https://customer-ensemble-api.open-meteo.com/v1/ensemble"
ENSEMBLE_API_KEY = open_meteo_api_key()


def fetch_ensemble_members(
    lat: float,
    lon: float,
    target_date: date,
    timezone: str,
    model: str = "ecmwf_ifs025",
    timeout: float = 15.0,
) -> np.ndarray | None:
    """Fetch 51-member daily max temperature ensemble from Open-Meteo.

    Args:
        lat, lon: station coordinates
        target_date: settlement date
        timezone: IANA timezone string
        model: ensemble model ID

    Returns:
        ndarray of shape (51,) with daily max temperatures in °F,
        or None on failure.
    """
    try:
        params = {
            "latitude": lat,
            "longitude": lon,
            "daily": "temperature_2m_max",
            "temperature_unit": "fahrenheit",
            "start_date": target_date.isoformat(),
            "end_date": target_date.isoformat(),
            "models": model,
            "timezone": timezone,
        }
        if ENSEMBLE_API_KEY:
            params["apikey"] = ENSEMBLE_API_KEY
        r = httpx.get(
            ENSEMBLE_API,
            params=params,
            timeout=timeout,
        )
        r.raise_for_status()
        data = r.json()

        daily = data.get("daily", {})
        # Member columns: temperature_2m_max_member01, etc.
        member_vals = []
        for key, vals in daily.items():
            if "member" in key and vals:
                member_vals.append(vals[0])

        # Also check non-member daily max (control)
        main_key = f"temperature_2m_max_{model}"
        if main_key not in daily:
            main_key = "temperature_2m_max"
        if main_key in daily and daily[main_key]:
            # This might be the control member or deterministic
            pass

        if not member_vals:
            logger.warning("No member data returned for %s/%s", lat, target_date)
            return None

        members = np.array(member_vals, dtype=float)
        logger.info("Ensemble for %s: %d members, mean=%.1f°F, std=%.1f°F",
                     target_date, len(members), np.mean(members), np.std(members))
        return members

    except Exception as e:
        logger.error("Ensemble fetch failed: %s", e)
        return None
