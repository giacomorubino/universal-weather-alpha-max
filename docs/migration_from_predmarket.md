# Migration from predmarket

## What was ported

| Component | Source | Adapted? |
|-----------|--------|----------|
| Station registry | `signal_config.ALL_CITIES` + `overnight_watcher.STATION_MAP` | Unified into single `StationRegistry` |
| Kalshi fee formula | `engine.py` | Ported exactly, unit tested |
| Quadratic interpolation | `extract_interpolated_tmax.py` | Ported with guardrails |
| Ensemble fetcher | `weather_forecasts.py` | Simplified, isolated |

## What was intentionally left behind

| Component | Reason |
|-----------|--------|
| `kde_edge` scoring | Anti-predictive on real ensemble data |
| `edge_std` ranking | Depends on lambda shrinkage, not used |
| Lambda/reliability layer | Collapsed to ~0 on real data, symptom not cause |
| Pseudo-ensemble generation | Ex-post calibrated, inflated backtest |
| Kernel dressing (KDE) | Replaced by direct geometry features |
| EMOS model | Did not beat KDE, both inferior to geometry |
| Hierarchical reliability | Not used in new scoring architecture |
| Daily position manager | Backtest showed net negative value |
| Passive scheduler | Execution complexity deferred to later phase |

## What remains in predmarket only

The `predmarket` repo retains all historical research, backtests, and the
original canonical strategy. It is not deprecated — it serves as the research
archive and baseline comparison system. UWAM is a production fork focused
on the geometry-first scoring path discovered through the real-ensemble
research program.
