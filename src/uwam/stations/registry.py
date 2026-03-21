"""Exact Kalshi settlement station registry.

Each city maps to the NWS/METAR station Kalshi uses for settlement,
with exact coordinates, IANA timezone, and Kalshi series ticker.

Settlement convention: Kalshi uses LOCAL STANDARD TIME midnight-to-midnight.
During DST, the effective window is 1:00 AM to 12:59 AM local clock time.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo


@dataclass(frozen=True)
class Station:
    """One Kalshi weather settlement station."""
    city: str
    series: str       # Kalshi series prefix (e.g., "KXHIGHCHI")
    icao: str         # METAR station ID
    lat: float        # station latitude
    lon: float        # station longitude
    tz: str           # IANA timezone
    backup_icao: str | None = None

    @property
    def timezone(self) -> ZoneInfo:
        return ZoneInfo(self.tz)

    def settlement_window_utc(self, target_date: date) -> tuple[datetime, datetime]:
        """Return (start_utc, end_utc) for the settlement day.

        Kalshi uses LOCAL STANDARD TIME midnight-to-midnight.
        """
        local_tz = self.timezone
        # Local midnight (start of day)
        local_start = datetime(target_date.year, target_date.month, target_date.day,
                               tzinfo=local_tz)
        local_end = local_start + timedelta(hours=23, minutes=59, seconds=59)
        utc_start = local_start.astimezone(ZoneInfo("UTC"))
        utc_end = local_end.astimezone(ZoneInfo("UTC"))
        return utc_start, utc_end


class StationRegistry:
    """Registry of all Kalshi weather settlement stations."""

    # Series tickers verified against Kalshi API + settled_markets.parquet 2026-03-16
    # Portland and Detroit removed (no Kalshi markets exist)
    # Houston migrated from KXHIGHHOU to KXHIGHTHOU
    # New Orleans, Oklahoma City, San Antonio added
    _STATIONS: dict[str, Station] = {
        "NYC": Station("NYC", "KXHIGHNY", "KNYC", 40.7828, -73.9653, "America/New_York", "KLGA"),
        "Denver": Station("Denver", "KXHIGHDEN", "KDEN", 39.8561, -104.6737, "America/Denver", "KAPA"),
        "Austin": Station("Austin", "KXHIGHAUS", "KAUS", 30.1975, -97.6664, "America/Chicago"),
        "Chicago": Station("Chicago", "KXHIGHCHI", "KMDW", 41.7868, -87.7522, "America/Chicago", "KORD"),
        "Miami": Station("Miami", "KXHIGHMIA", "KMIA", 25.7959, -80.287, "America/New_York", "KFLL"),
        "Houston": Station("Houston", "KXHIGHTHOU", "KHOU", 29.6454, -95.2789, "America/Chicago", "KIAH"),
        "Atlanta": Station("Atlanta", "KXHIGHTATL", "KATL", 33.6407, -84.4277, "America/New_York"),
        "Phoenix": Station("Phoenix", "KXHIGHTPHX", "KPHX", 33.4373, -112.0078, "America/Phoenix"),
        "Seattle": Station("Seattle", "KXHIGHTSEA", "KSEA", 47.4502, -122.3088, "America/Los_Angeles", "KBFI"),
        "Los Angeles": Station("Los Angeles", "KXHIGHLAX", "KLAX", 33.9416, -118.4085, "America/Los_Angeles"),
        "Minneapolis": Station("Minneapolis", "KXHIGHTMIN", "KMSP", 44.8848, -93.2223, "America/Chicago"),
        "San Francisco": Station("San Francisco", "KXHIGHTSFO", "KSFO", 37.6213, -122.379, "America/Los_Angeles"),
        "Dallas": Station("Dallas", "KXHIGHTDAL", "KDFW", 32.8998, -97.0403, "America/Chicago", "KDAL"),
        "Las Vegas": Station("Las Vegas", "KXHIGHTLV", "KLAS", 36.084, -115.1537, "America/Los_Angeles"),
        "Washington": Station("Washington", "KXHIGHTDC", "KDCA", 38.8512, -77.0402, "America/New_York"),
        "Boston": Station("Boston", "KXHIGHTBOS", "KBOS", 42.3656, -71.0096, "America/New_York"),
        "Philadelphia": Station("Philadelphia", "KXHIGHPHIL", "KPHL", 39.8744, -75.2424, "America/New_York"),
        "New Orleans": Station("New Orleans", "KXHIGHTNOLA", "KMSY", 29.9934, -90.258, "America/Chicago"),
        "Oklahoma City": Station("Oklahoma City", "KXHIGHTOKC", "KOKC", 35.3931, -97.6007, "America/Chicago"),
        "San Antonio": Station("San Antonio", "KXHIGHTSATX", "KSAT", 29.5337, -98.4698, "America/Chicago"),
    }

    @classmethod
    def get(cls, city: str) -> Station | None:
        return cls._STATIONS.get(city)

    @classmethod
    def all_cities(cls) -> list[str]:
        return list(cls._STATIONS.keys())

    @classmethod
    def all_stations(cls) -> dict[str, Station]:
        return dict(cls._STATIONS)

    @classmethod
    def series_to_city(cls) -> dict[str, str]:
        """Reverse map: series prefix → city name."""
        return {s.series: s.city for s in cls._STATIONS.values()}
