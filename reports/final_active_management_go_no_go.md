# Active Management — Go / No-Go Assessment

## What Was Built

A complete active position management layer for UWAM comprising:

### Core Infrastructure (Phase 1)
- **Position models**: EntrySnapshot (immutable), RevaluationSnapshot, PositionDecision
- **Position store**: Persistent JSONL + JSON index with in-memory lookup
- **State machine**: 8 states, explicit logged transitions
- **Schema versioning**: v1.0.0, forward-compatible

### PM→AM Reconciliation (Phase 2)
- Re-scores PM-held positions with fresh 00z ensemble
- Classifies: STILL_VALID / WEAKENED / INVALIDATED / OUTRANKED
- Automated exit on signal invalidation, reduce on moderate weakness
- This is the **highest-value active management component**

### Intraday Revaluation (Phase 3)
- Configurable checkpoint schedule (10 AM / 1 PM / 4 PM ET)
- Combines forecast refresh + market quotes + observations
- Full staleness classification per dimension

### Observation Overrides (Phase 4)
- Same-day bracket danger scoring from weather observations
- Running max proximity, current temp, warming risk, time pressure
- Contradiction flag when observations strongly oppose entry thesis
- Rule-based, conservative, auditable

### Staleness Detection (Phase 5)
- Four-level classification: FRESH → AGING → STALE → UNTRUSTWORTHY
- Per-dimension: forecast, observation, quote
- Same-day/next-day differentiated thresholds
- Combined staleness drives policy priority

### Policy Engine (Phase 6)
- 10-level priority cascade (information-based)
- HOLD / REDUCE / EXIT actions
- Min hold period (30 min) to prevent churn
- Separate reduce fraction (50% default)
- All decisions auditable with reason chains

### Market Stops (Phase 7)
- Secondary safety rails only (not primary)
- Spread blowout, adverse MTM without model support
- Strong model overrides market stop (intentional)

### Replay Framework (Phase 8)
- Four-variant comparison: baseline / pm_am / pm_am_intraday / full_active
- Per-variant: PnL, Sharpe, Sortino, max DD, hit rate
- Loss avoided / upside sacrificed decomposition
- City breakdown

### Daemon Integration (Phase 10)
- ActiveManager orchestrator with shadow/live/disabled modes
- Entry recording from OrderIntent fills
- PM→AM reconciliation hook for AM window
- Intraday revaluation hook for scheduled checkpoints

### Testing (Phase 12)
- **62 tests**, all passing
- **0 regressions** to existing 218 tests
- Coverage: models, staleness, observations, policy, reconciliation, market stops, revaluation, integration, store persistence

## File Inventory

### New modules (12 files, ~2,200 LOC)
```
src/uwam/positions/__init__.py
src/uwam/positions/models.py          # 250 LOC — core data models
src/uwam/positions/store.py           # 220 LOC — persistent store

src/uwam/active/__init__.py
src/uwam/active/staleness.py          # 140 LOC — freshness classification
src/uwam/active/observation_override.py  # 160 LOC — same-day danger scoring
src/uwam/active/revalue.py            # 180 LOC — revaluation engine
src/uwam/active/policy.py             # 250 LOC — decision engine
src/uwam/active/reconcile_pm_am.py    # 200 LOC — PM→AM reconciliation
src/uwam/active/market_stops.py       # 100 LOC — safety rails
src/uwam/active/scheduler.py          # 120 LOC — intraday schedule
src/uwam/active/manager.py            # 280 LOC — top-level orchestrator

src/uwam/replay/active_management_replay.py  # 350 LOC — replay framework
```

### New tests
```
tests/test_active_management.py        # 500 LOC — 62 tests
```

### New scripts
```
scripts/run_active_management_replay.py  # 120 LOC — replay runner
```

### New reports
```
reports/active_management_phase0_audit.md
reports/active_management_design.md
reports/final_active_management_go_no_go.md  (this file)
```

## What Is NOT Built Yet

1. **Live exit order execution** — SHADOW logs only; live sell-NO orders not implemented
2. **Weather observation data source** — Observation model exists but no METAR/API integration
3. **Vintage comparison study** (Phase 9) — framework exists but 00z vs 12z analysis not run
4. **Full daemon integration** — ActiveManager is ready but not wired into run_daemon.py
5. **Settlement reconciliation** — tracking management alpha in live requires settlement PnL attribution

## Go / No-Go Recommendation

### Shadow Mode: **GO**

The system is ready for shadow deployment:
- All 62 tests pass
- Zero regressions to existing tests
- Shadow mode logs decisions without executing trades
- Risk: zero (no real orders placed)
- Value: collects decision data to validate whether management adds value

**To enable shadow**: Wire `ActiveManager(mode="shadow_active")` into the daemon loop.

### Micro-Live: **NOT YET**

Prerequisites before micro-live:
1. Run replay against historical data → confirm PM→AM alpha is positive
2. Collect 14+ days of shadow decision data
3. Implement live exit order execution
4. Validate that exit orders work correctly on Kalshi API
5. Add observation data source (METAR or similar) for same-day contracts

### Full Live: **NOT YET**

Prerequisites beyond micro-live:
1. 30+ days of shadow-to-micro-live transition data
2. Confirmed positive management alpha in live (not just backtest)
3. Settlement reconciliation showing management adds net value
4. Observation layer validated on real weather data
5. Exit execution validated under real market conditions

## Critical Assumptions

1. **AM rescore approximation**: The replay uses mean-shifted ensembles as AM proxy.
   Real 00z vs 12z differences are more complex (shape changes, not just level shifts).
   This means replay results are indicative, not definitive.

2. **Exit cost**: Assumed 2% of NO bid as exit cost. Real exit costs depend on:
   - Current spread at exit time
   - Market depth
   - Time of day
   - These need live measurement

3. **Observation data**: The observation override module is ready but has no
   real data source. When integrated, it will need validation that METAR stations
   match Kalshi settlement stations.

4. **No calibrated P(NO)**: The system uses frac_in as an edge proxy, not a
   calibrated probability. Deterioration is measured in frac_in units, not
   true EV dollars. This is correct for v1 (since the entry engine uses the
   same metric) but a future upgrade could use calibrated probabilities for
   more precise EV-based exits.

## Next Steps

1. **Immediate**: Enable shadow mode in daemon
2. **Week 1-2**: Collect shadow decisions, run historical replay
3. **Week 2-3**: Integrate observation data source
4. **Week 3-4**: Implement live exit orders, start micro-live
5. **Ongoing**: Monitor management alpha, tune thresholds via replay sensitivity
