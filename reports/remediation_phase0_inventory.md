# Phase 0: Inventory and Freeze Report

## Date: 2026-03-18

## Code Path Classification

### CANONICAL (approved for production use)
| Path | Purpose | Status |
|------|---------|--------|
| `src/uwam/contracts/semantics.py` | Contract semantics engine | NEW (remediation) |
| `src/uwam/contracts/settlement_window.py` | LST settlement window | NEW (remediation) |
| `src/uwam/features/geometry.py` | NWS-aligned frac_in features | FIXED (remediation) |
| `src/uwam/metrics/core.py` | Canonical metrics methodology | NEW (remediation) |
| `src/uwam/config/remediated.py` | Remediated strategy config | NEW (remediation) |
| `src/uwam/replay/strict_engine.py` | Strict replay engine | NEW (remediation) |
| `src/uwam/signals/scorer.py` | FracIn scorer | EXISTING (unchanged) |
| `src/uwam/signals/selector.py` | Candidate selector | EXISTING (unchanged) |
| `src/uwam/execution/` | Order lifecycle | EXISTING (unchanged) |
| `src/uwam/data/kalshi_client.py` | Kalshi API client | EXISTING (unchanged) |
| `src/uwam/data/market_discovery.py` | Market discovery | EXISTING (unchanged) |
| `src/uwam/stations/registry.py` | Station registry | EXISTING (DST bug present, see below) |
| `scripts/run_shadow.py` | Canonical live runner | EXISTING (needs config update) |
| `scripts/run_strict_replay.py` | Canonical replay runner | NEW (remediation) |
| `scripts/run_permutation_tests.py` | Permutation tests | NEW (remediation) |

### DEPRECATED (replaced by remediation)
| Path | Reason | Replacement |
|------|--------|-------------|
| `src/uwam/config/strategy.py` | Data-mined city blacklist, Kelly hit rates | `config/remediated.py` |
| `src/uwam/replay/engine.py` | Inflated Sharpe, wrong boundary convention | `replay/strict_engine.py` |
| `src/uwam/risk/sizing.py` | Full-sample hardcoded hit rates | Fixed notional in remediated config |
| `scripts/run_replay.py` | Uses legacy engine | `scripts/run_strict_replay.py` |

### QUARANTINED (dangerous, must not be used for live)
| Path | Reason |
|------|--------|
| `scripts/quarantine/execute_new_signals.py` | Hardcoded dates, bypasses canonical runner |
| `scripts/quarantine/execute_mar17_top5.py` | Hardcoded dates, bypasses canonical runner |
| `scripts/quarantine/execute_mar18_new.py` | Hardcoded dates, manual Phoenix top-up |
| `scripts/quarantine/execute_top5_both.py` | Hardcoded dates, bypasses canonical runner |
| `scripts/quarantine/city_filter.py` | Full-sample data mining for city blacklist |
| `scripts/quarantine/strategy_optimization.py` | Uncontrolled 2000+ config sweep |

### SCAFFOLD (not yet implemented)
| Path | Purpose |
|------|---------|
| `src/uwam/analytics/` | Empty stub |
| `src/uwam/cli/` | Empty stub |
| `src/uwam/storage/` | Empty stub |
| `src/uwam/validation/` | Empty stub |

### DIAGNOSTIC (read-only, safe to keep)
28 analysis scripts in `scripts/` — all read-only, no live execution.

## Known Bugs in Existing Code

1. **`stations/registry.py:settlement_window_utc()`**: Uses clock midnight instead of LST midnight during DST. Fix: Use `contracts/settlement_window.py` instead.

2. **`features/geometry.py`** (NOW FIXED): Was using 1°F window for frac_in. Now uses NWS-aligned 2°F window.

3. **`replay/engine.py`** (NOW REPLACED): Sharpe excluded zero-PnL days, used ddof=0, sqrt(252).

4. **`config/strategy.py`**: Contains data-mined city blacklist and optimized parameters.

## Files NOT to Delete
All quarantined and deprecated files are preserved for reference and audit trail.
They are not deleted because the replacement paths need to be verified first.
