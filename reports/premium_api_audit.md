# Premium API Audit Report

**Date**: 2026-03-22 11:43 UTC
**Reference**: Austin (30.1975, -97.6664), target 2026-03-23
**API Key**: read from `.env`, not stored in this repository

## Model Summary

| Model | Provider | Doc Members | Actual Members | Doc Resolution | Observed Resolution | Mean (°F) | Std (°F) | Variables |
|-------|----------|------------|----------------|----------------|--------------------|-----------|-----------|-----------| 
| ECMWF IFS 0.25° | ECMWF | 51 | 50 | interpolated_from_3h | 1h_uniform | 86.98 | 1.42 | 31 |
| GFS 0.25° Ensemble | NOAA | 31 | 30 | interpolated_from_3h | 1h_uniform | 84.1 | 3.96 | 31 |
| GFS 0.5° Ensemble | NOAA | 31 | 30 | interpolated_from_3h | 1h_uniform | 85.42 | 3.61 | 31 |
| ICON Seamless | DWD | 40 | 39 | interpolated_from_3h | 1h_uniform | 87.68 | 1.59 | 31 |
| GEM Global | CMC | 21 | 20 | interpolated_from_3h | 1h_uniform | 88.58 | 2.67 | 31 |
| BOM ACCESS-GE | BOM | 18 | 17 | interpolated_from_3h | 1h_uniform | FAIL |  | 31 |

## Discrepancies

- **ECMWF IFS 0.25°**: doc=51 actual=50
- **GFS 0.25° Ensemble**: doc=31 actual=30
- **GFS 0.5° Ensemble**: doc=31 actual=30
- **ICON Seamless**: doc=40 actual=39
- **GEM Global**: doc=21 actual=20
- **BOM ACCESS-GE**: doc=18 actual=17
- **BOM ACCESS-GE**: errors: too few valid members (0)

## Variable Availability by Model

### ECMWF IFS 0.25°
- **Hourly available** (25): temperature_2m, cape, cloud_cover, cloud_cover_low, cloud_cover_mid, cloud_cover_high, shortwave_radiation, direct_radiation, diffuse_radiation, sunshine_duration, dew_point_2m, relative_humidity_2m, precipitation, rain, vapour_pressure_deficit, wind_speed_10m, wind_speed_80m, wind_direction_10m, wind_gusts_10m, surface_pressure, visibility, freezing_level_height, snow_depth, soil_temperature_0_to_10cm, soil_moisture_0_to_10cm
- **Pressure available** (6): temperature_850hPa, temperature_500hPa, geopotential_height_500hPa, geopotential_height_850hPa, wind_speed_850hPa, wind_speed_500hPa

### GFS 0.25° Ensemble
- **Hourly available** (25): temperature_2m, cape, cloud_cover, cloud_cover_low, cloud_cover_mid, cloud_cover_high, shortwave_radiation, direct_radiation, diffuse_radiation, sunshine_duration, dew_point_2m, relative_humidity_2m, precipitation, rain, vapour_pressure_deficit, wind_speed_10m, wind_speed_80m, wind_direction_10m, wind_gusts_10m, surface_pressure, visibility, freezing_level_height, snow_depth, soil_temperature_0_to_10cm, soil_moisture_0_to_10cm
- **Pressure available** (6): temperature_850hPa, temperature_500hPa, geopotential_height_500hPa, geopotential_height_850hPa, wind_speed_850hPa, wind_speed_500hPa

### GFS 0.5° Ensemble
- **Hourly available** (25): temperature_2m, cape, cloud_cover, cloud_cover_low, cloud_cover_mid, cloud_cover_high, shortwave_radiation, direct_radiation, diffuse_radiation, sunshine_duration, dew_point_2m, relative_humidity_2m, precipitation, rain, vapour_pressure_deficit, wind_speed_10m, wind_speed_80m, wind_direction_10m, wind_gusts_10m, surface_pressure, visibility, freezing_level_height, snow_depth, soil_temperature_0_to_10cm, soil_moisture_0_to_10cm
- **Pressure available** (6): temperature_850hPa, temperature_500hPa, geopotential_height_500hPa, geopotential_height_850hPa, wind_speed_850hPa, wind_speed_500hPa

### ICON Seamless
- **Hourly available** (25): temperature_2m, cape, cloud_cover, cloud_cover_low, cloud_cover_mid, cloud_cover_high, shortwave_radiation, direct_radiation, diffuse_radiation, sunshine_duration, dew_point_2m, relative_humidity_2m, precipitation, rain, vapour_pressure_deficit, wind_speed_10m, wind_speed_80m, wind_direction_10m, wind_gusts_10m, surface_pressure, visibility, freezing_level_height, snow_depth, soil_temperature_0_to_10cm, soil_moisture_0_to_10cm
- **Pressure available** (6): temperature_850hPa, temperature_500hPa, geopotential_height_500hPa, geopotential_height_850hPa, wind_speed_850hPa, wind_speed_500hPa

### GEM Global
- **Hourly available** (25): temperature_2m, cape, cloud_cover, cloud_cover_low, cloud_cover_mid, cloud_cover_high, shortwave_radiation, direct_radiation, diffuse_radiation, sunshine_duration, dew_point_2m, relative_humidity_2m, precipitation, rain, vapour_pressure_deficit, wind_speed_10m, wind_speed_80m, wind_direction_10m, wind_gusts_10m, surface_pressure, visibility, freezing_level_height, snow_depth, soil_temperature_0_to_10cm, soil_moisture_0_to_10cm
- **Pressure available** (6): temperature_850hPa, temperature_500hPa, geopotential_height_500hPa, geopotential_height_850hPa, wind_speed_850hPa, wind_speed_500hPa

### BOM ACCESS-GE
- **Hourly available** (25): temperature_2m, cape, cloud_cover, cloud_cover_low, cloud_cover_mid, cloud_cover_high, shortwave_radiation, direct_radiation, diffuse_radiation, sunshine_duration, dew_point_2m, relative_humidity_2m, precipitation, rain, vapour_pressure_deficit, wind_speed_10m, wind_speed_80m, wind_direction_10m, wind_gusts_10m, surface_pressure, visibility, freezing_level_height, snow_depth, soil_temperature_0_to_10cm, soil_moisture_0_to_10cm
- **Pressure available** (6): temperature_850hPa, temperature_500hPa, geopotential_height_500hPa, geopotential_height_850hPa, wind_speed_850hPa, wind_speed_500hPa

## Resolution Analysis

**CRITICAL**: Open-Meteo interpolates some models to 1-hourly from native 3h.
Do NOT apply V3 quadratic peak interpolation blindly on already-interpolated data.

- **ECMWF IFS 0.25°**: doc=interpolated_from_3h, observed=1h_uniform
- **GFS 0.25° Ensemble**: doc=interpolated_from_3h, observed=1h_uniform
- **GFS 0.5° Ensemble**: doc=interpolated_from_3h, observed=1h_uniform
- **ICON Seamless**: doc=interpolated_from_3h, observed=1h_uniform
- **GEM Global**: doc=interpolated_from_3h, observed=1h_uniform
- **BOM ACCESS-GE**: doc=interpolated_from_3h, observed=1h_uniform

## Recommendations

1. For models with interpolated hourly data, use conservative max-of-window instead of V3 quadratic.
2. Verify member counts periodically — they may change with API updates.
3. Archive every premium call for future reproducibility.
4. Use model-level combination, not naive member pooling.
