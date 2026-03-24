# UWAM Legacy Module Classification

**Last updated**: 2026-03-24

The V2 strategy (market mispricing) does NOT use ensemble forecasts, frac_in, calibration, or active position management. These modules are preserved but labeled LEGACY.

## V2 ACTIVE Modules (27 files)

These are the ONLY modules needed for the V2 strategy:

```
src/uwam/config/env.py              — Environment/API key loading
src/uwam/data/kalshi_client.py      — Kalshi API (orders, positions, balance)
src/uwam/data/market_discovery.py   — Contract discovery and parsing
src/uwam/contracts/semantics.py     — Settlement rules, bracket parsing
src/uwam/contracts/settlement_window.py — LST midnight-to-midnight windows
src/uwam/stations/registry.py       — 20-city station metadata
src/uwam/execution/order_executor.py    — Order execution orchestrator
src/uwam/execution/order_intent.py      — Order intent dataclass
src/uwam/execution/order_state.py       — Order state machine
src/uwam/execution/order_verifier.py    — Fill verification
src/uwam/execution/execution_logger.py  — JSONL execution logging
src/uwam/execution/market_checks.py     — Pre-order safety checks
src/uwam/risk/sizing.py             — Fixed $50 notional sizing
src/uwam/risk/limits.py             — Daily/city caps
src/uwam/daemon/cycle.py            — Trading cycle orchestrator
src/uwam/daemon/scheduler.py        — Trading window scheduler
src/uwam/daemon/state.py            — Persistent daemon state
src/uwam/metrics/core.py            — Sharpe, hit rate, PnL metrics
```

## V2 ACTIVE Scripts (4 files)

```
scripts/run_uwam_signal.py          — V2 production runner (THE canonical script)
scripts/comprehensive_backtest.py   — V2 backtest with Monte Carlo, NWS CLI
scripts/collect_nws_cli.py          — NWS CLI data collector
scripts/collect_openmeteo_obs.py    — Observation data collector
```

## LEGACY Modules (DO NOT USE for V2)

### Ensemble/Forecast (not needed — V2 has no model)
```
src/uwam/forecasts/ensemble_fetcher.py  — ECMWF 51-member fetch
src/uwam/forecasts/tmax_extractor.py    — Tmax extraction from ensemble
src/uwam/features/geometry.py           — frac_in/frac_above/frac_below
src/uwam/features/tmax_interpolation.py — Quadratic peak interpolation
```

### Calibration (not needed — V2 doesn't estimate probabilities)
```
src/uwam/calibration/calibrator.py  — Isotonic frac_in → P(YES)
src/uwam/calibration/drift.py       — Calibration drift monitoring
```

### Premium Multi-Model (not needed — V2 has no model)
```
src/uwam/premium/archive.py         — Multi-model archive
src/uwam/premium/disagreement.py    — Inter-model variance decomposition
src/uwam/premium/enhanced_policy.py — Disagreement policy overlay
src/uwam/premium/fetcher.py         — Multi-model fetcher
src/uwam/premium/mixture.py         — Mixture pricing
src/uwam/premium/model_metadata.py  — Model specs
src/uwam/premium/revaluation.py     — Multi-model revaluation
src/uwam/premium/skill_study.py     — Model skill analysis
```

### Active Management (not needed — V2 is entry-only)
```
src/uwam/active/manager.py          — Intraday position management
src/uwam/active/policy.py           — Hold/reduce/exit decisions
src/uwam/active/scheduler.py        — Intraday checkpoints
src/uwam/active/market_stops.py     — Stop logic
src/uwam/active/reconcile_pm_am.py  — PM→AM reconciliation
src/uwam/active/revalue.py          — Position revaluation
src/uwam/active/observation_override.py — Same-day temp overrides
src/uwam/active/staleness.py        — Quote freshness
```

### Old Replay Engines (replaced by comprehensive_backtest.py)
```
src/uwam/replay/engine.py           — frac_in V3 replay
src/uwam/replay/strict_engine.py    — Strict replay variant
src/uwam/replay/active_management_replay.py — Active management replay
```

### Signals (V2 uses simple price filter, no scoring)
```
src/uwam/signals/scorer.py          — frac_in scoring
```

### Old Config
```
src/uwam/config/remediated.py       — Old remediation config
```

## LEGACY Scripts (130+ files)

All scripts in `scripts/` EXCEPT the 4 V2-active scripts listed above are LEGACY. This includes:
- All `_exec_*.py`, `_exit_*.py`, `_check_*.py` (manual one-off execution)
- All old daemon variants (`_daemon_*.py`)
- All old backtest scripts (`daemon_backtest.py`, `honest_backtest.py`, etc.)
- All ensemble/forecast scripts (`audit_premium_models.py`, `disagreement_scan.py`, etc.)
- All analysis scripts (`calibrated_replay.py`, `sizing_research.py`, etc.)

## Rule

When the user says "run UWAM signal" or "run UWAM daemon", ALWAYS use:
```
scripts/run_uwam_signal.py
```

NEVER use the old frac_in pipeline (`_daemon_exact.py`, `_daemon_full.py`, `run_daemon.py`, etc.)
