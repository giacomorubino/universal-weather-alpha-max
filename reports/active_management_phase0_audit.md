# Phase 0 — Active Management Audit

## Current Daemon Flow Map

### Entry Path (run_daemon.py → cycle.py)

```
DaemonRunner.run()
  └─ _tick()
       ├─ Daily reset (midnight ET)
       ├─ Kill switch check
       ├─ Daily loss limit ($100)
       ├─ Window check → get_active_window(now_et)
       │   • secondary_am: 4:30-5:30 AM ET → target today (offset=0)
       │   • primary_pm: 5:50-6:30 PM ET → target tomorrow (offset=1)
       ├─ Cycle spacing (5 min)
       └─ run_signal_cycle()
            ├─ Connect KalshiClient
            ├─ Check balance ≥ $50
            ├─ Get positions → held_set (for dedup)
            ├─ Discover B-only contracts, YES < 30c
            ├─ Quote filter (bid_ask only)
            ├─ For each contract:
            │   ├─ Fetch ensemble per city (Open-Meteo ECMWF 51-member)
            │   ├─ V3 quadratic tmax extraction
            │   ├─ compute_geometry_features → frac_in
            │   ├─ Filter: frac_in ≥ 0.55
            │   └─ FracInScorer.score_candidate()
            ├─ Dedup against held_set
            ├─ Sort by frac_in descending
            ├─ Fixed notional sizing ($50, cap $200)
            ├─ Risk checks (daily $500, city $200)
            ├─ Quote drift check (live only, ≤2c)
            ├─ Build OrderIntents with QuoteSnapshot + ScoreSnapshot
            └─ OrderExecutor.execute_cycle(intents)
                 ├─ Pre-order checks (8 gates)
                 ├─ place_order() or dry_run skip
                 └─ Log to JSONL
```

### Where Positions Are Loaded

1. **DaemonState.held_tickers** (list[str]): Tickers from current trading day's fills. Reset at midnight ET.
2. **client.get_positions()**: Live Kalshi API call returning position_fp per ticker.
3. **Merge**: `held_set = set(state.held_tickers) ∪ {live positions with qty≠0}`

### What Information Is Persisted

**DaemonState** (`data/daemon/daemon_state.json`):
- current_date, last_cycle_utc
- daily_pnl (not actually updated by settlement reconciliation — always 0.0)
- daily_notional, city_notional
- held_tickers (list of ticker strings — NO entry metadata)
- consecutive_errors, total_cycles_today, killed

**Execution Logs** (`data/daemon/`):
- `intents.jsonl`: Full OrderIntent with QuoteSnapshot + ScoreSnapshot
- `orders.jsonl`: State transitions + pre-order check results
- `trades.jsonl`: Cycle summaries (n_discovered, n_filled, tickers, etc.)
- `errors.jsonl`: Exceptions

### Critical Gaps for Active Management

#### 1. NO Entry Snapshots

The current system discards the full entry context after order submission.
`held_tickers` is a bare list of strings — no entry price, no score, no features, no timestamp.

The `intents.jsonl` does contain full OrderIntent records, but:
- They're append-only logs, not indexed
- No structured lookup by ticker
- No distinction between filled vs. attempted
- Would need to be parsed and cross-referenced with `orders.jsonl` to get fill state

**Required**: A structured position store with immutable entry snapshots.

#### 2. NO Revaluation Path

There is no code path that re-scores existing positions.
The cycle only scores new candidates; held tickers are excluded (dedup).

**Required**: Revalue path that loads held positions, re-fetches ensemble, re-computes geometry, and produces RevaluationSnapshot objects.

#### 3. NO Intraday Checkpoints

The daemon only runs during two windows:
- AM: 4:30-5:30 AM ET
- PM: 5:50-6:30 PM ET

No revaluation runs between these windows. Same-day positions entered at AM are unmanaged until settlement (midnight LST).

**Required**: Additional revaluation checkpoints (configurable schedule) for same-day positions.

#### 4. NO Observation Integration

No weather observation data is fetched at any point. The system is purely forecast-driven.

For same-day positions, current temperature observations (METAR/MOS) could provide critical position management signals.

**Required**: Observation data source + running-max tracking for same-day contracts.

#### 5. NO Exit/Reduce Capability

The Kalshi client has `place_order()` but no active management orders are ever placed.
The system only buys NO; it never sells NO (to close a position).

To close a NO position on Kalshi: sell NO at the bid, or equivalently buy YES.
API: `place_order(ticker, side="no", action="sell", count=N, price=bid_cents)`

**Required**: Exit order logic via sell NO or buy YES.

#### 6. Daily PnL Never Updated

`state.daily_pnl` starts at 0.0 and is never updated by settlement reconciliation.
It's checked against `DAILY_LOSS_LIMIT = 100.0` but always passes.

**Impact**: Low for active management (we'll track PnL separately), but worth noting.

#### 7. Window-to-Position Mapping Is Implicit

The current system doesn't tag which window a position came from.
A position entered at PM (tomorrow's contracts) vs AM (today's contracts) has different management needs. This is currently not tracked.

**Required**: Entry window source in position metadata.

#### 8. Forecast Objects Not Retained

After scoring, the ensemble member arrays are discarded (local to cycle function).
At revaluation time, we'd need to re-fetch or load a cached version.

**Required**: Either forecast caching or acceptance of re-fetch at revaluation.

### Available Infrastructure for Reuse

| Component | Reusable? | Notes |
|-----------|-----------|-------|
| KalshiClient | YES | Full trading API, can place sell orders |
| extract_member_tmax_v3 | YES | Re-fetch ensemble at revaluation time |
| compute_geometry_features | YES | Re-score with fresh data |
| FracInScorer | YES | Re-score candidates |
| kalshi_fee / kalshi_entry_fee | YES | Fee computation |
| no_pnl_per_contract | YES | PnL attribution |
| OrderExecutor | PARTIAL | Can submit exit orders, but built for entries |
| ExecutionLogger | YES | Append-only JSONL |
| DaemonState | EXTEND | Needs position store reference |

### Verdict

The daemon is a clean entry engine with no position management infrastructure.
Everything needed for active management must be built from scratch:

1. Position model with entry snapshots
2. Position store (persistent, indexed)
3. Revaluation pipeline
4. Observation data source
5. Staleness framework
6. Policy engine (hold/reduce/exit)
7. Exit order builder
8. Management logging
9. Daemon integration (additional checkpoints)
10. Replay framework for historical testing

The good news: the interfaces are clean and modular. The entry engine doesn't need to change — the active manager layers on top.
