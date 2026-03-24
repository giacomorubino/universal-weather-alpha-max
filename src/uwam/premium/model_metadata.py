"""Premium model metadata — ex-ante definitions for each ensemble model.

Every field here is either:
  - documented by Open-Meteo,
  - or explicitly marked as "verify empirically" and populated by the audit.

Do NOT assume docs match runtime. The audit script fills in actual_ fields.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class TemporalResolution(str, Enum):
    """Whether hourly data are native or interpolated by the API."""
    NATIVE_HOURLY = "native_hourly"
    INTERPOLATED_FROM_3H = "interpolated_from_3h"
    INTERPOLATED_FROM_6H = "interpolated_from_6h"
    UNKNOWN = "unknown"


@dataclass
class ModelSpec:
    """Ex-ante specification for one ensemble model.

    Fields prefixed with doc_ are from Open-Meteo documentation.
    Fields prefixed with actual_ are populated by the empirical audit.
    """
    # ── Identity ──
    model_id: str               # Open-Meteo model parameter value
    display_name: str           # Human-readable name
    provider: str               # e.g. "ECMWF", "NOAA", "DWD", "CMC", "BOM"

    # ── Documented specs ──
    doc_member_count: int       # Members per docs (including or excluding control)
    doc_update_cadence_hours: int  # How often the model updates (hours)
    doc_forecast_horizon_hours: int  # Max forecast horizon
    doc_native_resolution: TemporalResolution  # Native temporal resolution
    doc_spatial_resolution: str  # e.g. "0.25°", "0.5°"

    # ── Variables ──
    # Core variable we always need
    has_temperature_2m: bool = True
    # Additional premium variables (verified by audit)
    doc_has_cape: bool = False
    doc_has_cloud_cover: bool = False
    doc_has_radiation: bool = False
    doc_has_precipitation: bool = False
    doc_has_wind: bool = False
    doc_has_pressure_levels: bool = False
    doc_has_soil: bool = False

    # ── Empirical audit results (filled by audit script) ──
    actual_member_count: int | None = None
    actual_hourly_resolution: TemporalResolution = TemporalResolution.UNKNOWN
    actual_variables_available: list[str] = field(default_factory=list)
    actual_pressure_variables: list[str] = field(default_factory=list)
    actual_max_horizon_hours: int | None = None
    audit_timestamp: str | None = None
    audit_notes: list[str] = field(default_factory=list)

    @property
    def is_audited(self) -> bool:
        return self.actual_member_count is not None

    @property
    def member_count(self) -> int:
        """Best estimate of member count (actual if audited, else docs)."""
        return self.actual_member_count if self.actual_member_count is not None else self.doc_member_count

    @property
    def is_interpolated(self) -> bool:
        """Whether this model's hourly data are API-interpolated (not native)."""
        res = self.actual_hourly_resolution if self.is_audited else self.doc_native_resolution
        return res in (TemporalResolution.INTERPOLATED_FROM_3H,
                       TemporalResolution.INTERPOLATED_FROM_6H)


# ═══════════════════════════════════════════════════════════════════
#  EX-ANTE MODEL DEFINITIONS
# ═══════════════════════════════════════════════════════════════════
# These are from Open-Meteo documentation. audit_premium_models.py
# verifies them empirically and fills actual_ fields.

ECMWF_IFS025 = ModelSpec(
    model_id="ecmwf_ifs025",
    display_name="ECMWF IFS 0.25°",
    provider="ECMWF",
    doc_member_count=51,  # actual=50 (control/member00 not in member columns)
    doc_update_cadence_hours=6,
    doc_forecast_horizon_hours=360,
    doc_native_resolution=TemporalResolution.INTERPOLATED_FROM_3H,
    doc_spatial_resolution="0.25°",
    doc_has_cape=True,
    doc_has_cloud_cover=True,
    doc_has_radiation=True,
    doc_has_precipitation=True,
    doc_has_wind=True,
    doc_has_pressure_levels=True,
    doc_has_soil=True,
)

GFS_025 = ModelSpec(
    model_id="gfs025",
    display_name="GFS 0.25° Ensemble",
    provider="NOAA",
    doc_member_count=31,
    doc_update_cadence_hours=6,
    doc_forecast_horizon_hours=384,
    doc_native_resolution=TemporalResolution.INTERPOLATED_FROM_3H,
    doc_spatial_resolution="0.25°",
    doc_has_cape=True,
    doc_has_cloud_cover=True,
    doc_has_radiation=True,
    doc_has_precipitation=True,
    doc_has_wind=True,
    doc_has_pressure_levels=True,
    doc_has_soil=False,
)

GFS_05 = ModelSpec(
    model_id="gfs05",
    display_name="GFS 0.5° Ensemble",
    provider="NOAA",
    doc_member_count=31,
    doc_update_cadence_hours=6,
    doc_forecast_horizon_hours=384,
    doc_native_resolution=TemporalResolution.INTERPOLATED_FROM_3H,
    doc_spatial_resolution="0.5°",
    doc_has_cape=True,
    doc_has_cloud_cover=True,
    doc_has_radiation=True,
    doc_has_precipitation=True,
    doc_has_wind=True,
    doc_has_pressure_levels=True,
    doc_has_soil=False,
)

ICON_SEAMLESS = ModelSpec(
    model_id="icon_seamless",
    display_name="ICON Seamless",
    provider="DWD",
    doc_member_count=40,
    doc_update_cadence_hours=12,
    doc_forecast_horizon_hours=180,
    doc_native_resolution=TemporalResolution.INTERPOLATED_FROM_3H,
    doc_spatial_resolution="0.25°",
    doc_has_cape=True,
    doc_has_cloud_cover=True,
    doc_has_radiation=True,
    doc_has_precipitation=True,
    doc_has_wind=True,
    doc_has_pressure_levels=True,
    doc_has_soil=False,
)

GEM_GLOBAL = ModelSpec(
    model_id="gem_global",
    display_name="GEM Global",
    provider="CMC",
    doc_member_count=21,  # actual=20
    doc_update_cadence_hours=12,
    doc_forecast_horizon_hours=384,
    doc_native_resolution=TemporalResolution.INTERPOLATED_FROM_3H,
    doc_spatial_resolution="0.25°",
    doc_has_cape=True,  # empirically verified 2026-03-22
    doc_has_cloud_cover=True,
    doc_has_radiation=True,
    doc_has_precipitation=True,
    doc_has_wind=True,
    doc_has_pressure_levels=True,
    doc_has_soil=False,
)

BOM_ACCESS = ModelSpec(
    model_id="bom_access_global_ensemble",
    display_name="BOM ACCESS-GE",
    provider="BOM",
    doc_member_count=18,  # actual=17; ALL NaN for US targets — UNUSABLE
    doc_update_cadence_hours=12,
    doc_forecast_horizon_hours=240,
    doc_native_resolution=TemporalResolution.INTERPOLATED_FROM_3H,
    doc_spatial_resolution="0.4°",
    doc_has_cape=False,
    doc_has_cloud_cover=True,
    doc_has_radiation=True,
    doc_has_precipitation=True,
    doc_has_wind=True,
    doc_has_pressure_levels=True,
    doc_has_soil=False,
)

# ── Registry of all models we intend to use ──
ALL_MODELS: dict[str, ModelSpec] = {
    m.model_id: m for m in [
        ECMWF_IFS025, GFS_025, GFS_05, ICON_SEAMLESS, GEM_GLOBAL, BOM_ACCESS,
    ]
}

# Models considered production-grade for trading signals
PRODUCTION_MODELS: list[str] = [
    "ecmwf_ifs025",  # anchor model
    "gfs025",        # independent NWP, wider spread
    "icon_seamless", # European independent
    "gem_global",    # Canadian independent
]

# Models for research/comparison only
RESEARCH_MODELS: list[str] = [
    "gfs05",  # coarser GFS, compare with gfs025
]

# EXCLUDED — do not use:
# bom_access_global_ensemble: returns all NaN for US targets (empirically verified 2026-03-22)
