# Active Management System — Full Architecture & Design

## Overview

The UWAM Active Management System transforms the current entry-only daemon into
a full intraday position engine. It automatically revalues held positions,
detects edge deterioration, and exits/reduces positions when the supporting
information degrades.

**Key principle**: Information-based exits, not price-based stops.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    ACTIVE MANAGER                            │
│  (src/uwam/active/manager.py)                                │
│                                                              │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌───────────┐  │
│  │ PM→AM    │  │ Intraday │  │ Policy   │  │ Market    │  │
│  │ Reconcile│  │ Revalue  │  │ Engine   │  │ Stops     │  │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └─────┬─────┘  │
│       │              │              │               │        │
│  ┌────┴──────────────┴──────────────┴───────────────┴──┐    │
│  │           POSITION STORE                             │    │
│  │  EntrySnapshot → RevaluationSnapshot → Decision      │    │
│  │  (data/positions/*.jsonl + active.json)               │    │
│  └──────────────────────────────────────────────────────┘    │
│                                                              │
│  Supporting layers:                                          │
│  ┌────────────┐  ┌──────────────────┐  ┌──────────────┐    │
│  │ Staleness  │  │ Observation      │  │ Scheduler    │    │
│  │ Detection  │  │ Override         │  │ (intraday)   │    │
│  └────────────┘  └──────────────────┘  └──────────────┘    │
└─────────────────────────────────────────────────────────────┘
```

## Module Map

| Module | Purpose | Phase |
|--------|---------|-------|
| `positions/models.py` | EntrySnapshot, RevaluationSnapshot, PositionDecision, states | 1 |
| `positions/store.py` | Persistent position store with JSONL + JSON index | 1 |
| `active/reconcile_pm_am.py` | PM→AM reconciliation engine | 2 |
| `active/revalue.py` | Revaluation engine (forecast + quote + observation) | 3 |
| `active/observation_override.py` | Same-day weather observation danger scoring | 4 |
| `active/staleness.py` | Freshness classification (forecast/observation/quote) | 5 |
| `active/policy.py` | HOLD/REDUCE/EXIT decision engine | 6 |
| `active/market_stops.py` | Secondary market-based safety rails | 7 |
| `active/scheduler.py` | Intraday revaluation checkpoints | 3 |
| `active/manager.py` | Top-level orchestrator | 10 |
| `replay/active_management_replay.py` | Historical active management replay | 8 |

## Position State Machine

```
OPEN_FRESH ──→ OPEN_VALIDATED ──→ OPEN_WEAKENED ──→ REDUCE_SIGNALLED ──→ CLOSED
    │               │                    │                │
    │               ├──→ OPEN_STALE ─────┤                │
    │               │                    │                │
    └───────────────┴──→ EXIT_SIGNALLED ─┴────────────────┘
```

## Decision Priority Order

1. **Hard invalidation**: PM→AM ticker no longer qualifies + weak signal
2. **Observation contradiction**: Running max inside bracket (same-day)
3. **Severe edge deterioration**: frac_in dropped > 0.25 from entry
4. **Moderate deterioration**: frac_in dropped > 0.15 → REDUCE
5. **Untrustworthy data**: No fresh inputs → EXIT
6. **Stale same-day data** → REDUCE
7. **Observation danger** ≥ 0.6 → REDUCE
8. **Rank-based** (if capital constrained): outranked + deteriorated
9. **Market stops** (secondary): spread blowout, adverse MTM without model support
10. **Default**: HOLD with appropriate state tag

## Key Design Decisions

### 1. Information stops before price stops

The system never exits purely because the price moved. It exits because:
- The frac_in signal deteriorated (forecast update)
- Observations contradict the thesis (same-day)
- Supporting data is too stale to trust

Price stops are secondary safety rails only, and they require model weakness
to trigger (strong model + adverse MTM → hold).

### 2. Same-day vs next-day distinction

Same-day positions (AM window targets today) have:
- Tighter staleness thresholds
- Observation-aware management
- Scheduled intraday revaluation

Next-day positions (PM window targets tomorrow) have:
- Looser staleness thresholds
- No observation layer (settlement hasn't started)
- PM→AM reconciliation as primary management

### 3. REDUCE before EXIT

Not every weakening requires a full exit. REDUCE (to 50% by default):
- Preserves optionality if thesis partially recovers
- Avoids churn from transient signal noise
- Is the appropriate response for moderate deterioration

### 4. Minimum hold period

Positions must be held at least 30 minutes before any management action.
This prevents:
- Immediate churn from entry-time noise
- Oscillation between entry and management engines
- Excessive exit costs from short-lived positions

### 5. Replayable and auditable

Every decision is logged with:
- Full revaluation snapshot at decision time
- Primary trigger and all contributing reasons
- Entry snapshot reference
- No hidden state or side-channel information

## Deployment Modes

| Mode | Entry | Revaluation | Decisions | Exits | |
|------|-------|-------------|-----------|-------|---|
| `disabled` | Normal | None | None | None | Baseline |
| `shadow_active` | Normal + snapshots | Full | Logged | Logged only | Shadow |
| `live_active` | Normal + snapshots | Full | Logged | Executed | Live |

## Observation Danger Score

For same-day NO bracket positions, danger is computed from:

```
danger = 0.40 × running_max_proximity
       + 0.25 × current_temp_proximity
       + 0.20 × warming_risk
       + 0.15 × time_factor × max(proximity)
```

Where:
- `running_max_proximity`: 1.0 if running max is inside bracket, 0 if 5°F+ away
- `current_temp_proximity`: 0.7 if current temp inside bracket, decays with distance
- `warming_risk`: positive slope × time remaining → potential to reach bracket
- `time_factor`: 0.2 (near close) to 1.0 (many hours left)

Contradiction = danger ≥ 0.7 AND running max inside bracket.

## Staleness Framework

| Dimension | FRESH | AGING | STALE | UNTRUSTWORTHY |
|-----------|-------|-------|-------|---------------|
| Forecast (next-day) | <14h | <20h | <30h | >30h |
| Forecast (same-day) | <6h | <10h | <14h | >14h |
| Observation | <30m | <60m | <120m | >120m |
| Quote | <60s | <300s | <600s | >600s |

Overall = worst of all dimensions.

## Data Persistence

```
data/positions/
├── positions.jsonl      # Entry snapshots (append-only)
├── revaluations.jsonl   # Revaluation snapshots (append-only)
├── decisions.jsonl      # Policy decisions (append-only)
├── events.jsonl         # Lifecycle state transitions
└── active.json          # Current active positions (overwritten)
```

## Testing

62 tests covering:
- Position model serialization (4 tests)
- Staleness classification (10 tests)
- Observation overrides (6 tests)
- Policy decisions (13 tests)
- PM→AM reconciliation (5 tests)
- Market stops (5 tests)
- Revaluation (5 tests)
- Integration scenarios (5 tests)
- Position store persistence (5 tests)
- Edge cases (4 tests)
