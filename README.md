# Universal Weather Alpha Max (UWAM)

Automated Kalshi daily high-temperature trading system. Exploits systematic ECMWF ensemble underdispersion via geometry-first scoring on real 51-member ensemble data.

## Strategy Summary

| Parameter | Value | Source |
|-----------|-------|--------|
| **Signal** | `frac_in` >= 0.55 | Walk-forward optimized (converged 0.55-0.70) |
| **Universe** | YES < 30c, B-contracts only | Structural NO premium + underdispersion |
| **Side** | NO only | 92% NO hit rate (IS); OOS validated |
| **Sizing** | Fixed $50/trade | Walk-forward: Sharpe 4.896, DD 8.6% |
| **Cities** | 18/20 (excl. Boston, Phoenix) | Walk-forward OOS negative PnL |
| **Daily cap** | $500 notional | ~10 trades/day |
| **City cap** | $200/city/day | Max ~4 trades per city |
| **EV/trade** | $1.54 net of fees | In-sample estimate |
| **Backtest Sharpe** | ~3.96 (base case, fees+slippage) | Honest walk-forward replay |

## Why It Works

The ECMWF 51-member ensemble is dramatically miscalibrated for Kalshi 2-degree-F bracket contracts:

1. **Underdispersion**: Ensemble spread (~0.5-1.0 F) is far narrower than real forecast error (~2-4 F)
2. **Narrow brackets**: 2 F geometry amplifies underdispersion -- when ensemble clusters inside a bracket, it implies 50-100% probability, but actual settlement rate is only ~8-15%
3. **Market prices embed this overconfidence**: YES prices at 20-30c reflect ensemble-derived P(YES) estimates that are systematically too high
4. **`frac_in` is NOT a probability** -- it is an overconfidence/concentration indicator. Higher frac_in = more ensemble members crammed into the bracket = more overpriced YES = better NO trade

The daemon sells NO contracts when the ensemble is maximally concentrated inside a bracket (frac_in >= 0.55), exploiting the gap between implied and actual settlement probability.

## Architecture

```
src/uwam/
  config/        Strategy spec, environment loading, deployment modes
  contracts/     Kalshi settlement semantics (NWS rounding, fee formula)
  stations/      Settlement station registry (20 cities, lat/lon/tz/ICAO)
  forecasts/     ECMWF 51-member ensemble fetch + V3 quadratic Tmax extraction
  features/      Contract-relative geometry (frac_in, frac_above, frac_below, z-scores)
  signals/       FracInScorer + ScoredCandidate
  calibration/   Isotonic calibrator (frac_in -> P(YES)) + drift monitoring
  risk/          Order sizing (fixed notional, Kelly), fee calculation
  execution/     Order placement: intent -> checks -> submit -> verify -> log
  data/          Kalshi V2 API client (RSA-PSS auth), market discovery
  daemon/        Autonomous trading loop (scheduler, state, signal cycle)
  replay/        Historical replay engine
  monitoring/    Shadow logging, PnL dashboard
  analytics/     Post-trade analytics
  metrics/       Strategy performance metrics
  storage/       Data persistence
  validation/    Data quality checks
  cli/           Command-line interface

scripts/
  run_daemon.py          Main daemon entry point
  daemon_backtest.py     Historical daemon replay
  honest_backtest.py     Walk-forward honest backtest (no look-ahead)
  sizing_research.py     Walk-forward sizing strategy comparison
  run_replay.py          Full historical replay
  run_shadow.py          Shadow mode (log signals, no orders)
  calibrated_replay.py   Replay with calibrated sizing
  ...                    Research/analysis scripts

tests/
  test_calibration.py        Calibrator unit tests
  test_contract_semantics.py Settlement rule verification
  test_execution.py          Execution layer tests
  test_features.py           Geometry feature tests
  test_metrics.py            Performance metric tests
  test_risk_controls.py      Risk control tests
  test_settlement_windows.py Settlement window tests
```

## Daemon Pipeline (End-to-End)

The daemon runs as a continuous loop with two trading windows per day, timed to fresh ECMWF ensemble data availability:

### Trading Windows
| Window | Time (ET) | ECMWF Run | Target | Forecast Age |
|--------|-----------|-----------|--------|-------------|
| Secondary (AM) | 4:30-5:30 AM | 00z | Today's contracts | ~8.5h |
| Primary (PM) | 5:50-6:30 PM | 12z | Tomorrow's contracts | ~10h |

### Signal Cycle Pipeline

```
1. CONNECT     Kalshi API (RSA-PSS auth, trade or read-only mode)
2. BALANCE     Check >= $50 minimum balance
3. POSITIONS   Get held tickers for cross-cycle dedup
4. DISCOVER    Kalshi V2 markets -> B-only contracts, YES < 30c, excl Boston/Phoenix
5. QUOTE       Filter: bid_ask price source only (reject stale/illiquid)
6. ENSEMBLE    Fetch ECMWF IFS ENS 51-member via Open-Meteo per city
                V3 quadratic peak interpolation, LST midnight-to-midnight window
                Require >= 30 valid members per city
7. GEOMETRY    Compute frac_in using NWS-aligned bracket membership:
                Bracket IN window = [low - 0.5, high + 0.5) for NWS round-half-up
8. FILTER      frac_in >= 0.55 (walk-forward converged threshold)
9. DEDUP       Remove tickers already held (cross-cycle)
10. SIZE       Fixed $50 notional per trade, $200 max per trade
11. RISK       Daily notional <= $500, city notional <= $200/city
12. DRIFT      Re-fetch orderbook, reject if quote drifted > 2c (live mode)
13. EXECUTE    OrderExecutor: 8 safety checks -> submit -> verify -> JSONL log
14. STATE      Atomic JSON save: daily counters, held tickers, error tracking
```

### Safety Gates (All Fail-Closed)

Every order must pass all 8 pre-execution checks:

1. **Quote freshness** <= 60s
2. **Two-sided orderbook** present
3. **Spread** <= 10c
4. **Price sanity** [1c, 99c]
5. **Sufficient balance**
6. **Ensemble quality** >= 30 valid members per city
7. **No duplicate tickers** (cross-cycle dedup via persistent state)
8. **Quote drift** <= 2c (re-check before execution in live mode)

### Daemon State Machine

```
STARTUP -> load state from JSON (or fresh if missing/corrupt)
  |
  v
DAILY RESET -> midnight ET: clear daily counters, held tickers
  |
  v
KILL CHECK -> if killed flag set, shutdown gracefully
  |
  v
LOSS CHECK -> if daily PnL < -$100, sleep until tomorrow
  |
  v
WINDOW CHECK -> if outside trading window, sleep until next window opens
  |                (hourly wakeup for re-check)
  v
CYCLE SPACING -> wait 5min since last cycle
  |
  v
RUN CYCLE -> execute full signal pipeline
  |
  v
SAVE STATE -> atomic JSON write (daily counters, held tickers, error count)
  |
  v
LOOP -> back to DAILY RESET
```

Error handling: exponential backoff (30s, 60s, 120s, ..., max 5min). After 10+ consecutive errors, writes ALERT.txt for external monitoring.

## Key Modules Deep Dive

### Forecasts: V3 Tmax Extraction (`forecasts/tmax_extractor.py`)
- Source: Open-Meteo ECMWF IFS ENS 51-member ensemble
- Quadratic peak interpolation per member (not raw hourly max)
- Settlement window: LOCAL STANDARD TIME midnight-to-midnight (handles DST)
- Returns array of (51,) interpolated daily max values in Fahrenheit

### Features: Geometry (`features/geometry.py`)
- NWS rounding convention: temperature T rounds to integer N if N-0.5 <= T < N+0.5
- Bracket IN window = [low - 0.5, high + 0.5) -- 2 F effective for standard brackets
- Computes: frac_in, frac_above, frac_below, frac_outside, z_lower, z_upper, ens_mean, ens_std
- Tail contracts: frac_in forced to 0.0 (excluded from bracket ranking)

### Contract Semantics (`contracts/semantics.py`)
- Verified against 41,343 settled Kalshi markets
- Bracket families: 2-degree blocks tiling the integer line
- Settlement: NWS daily high, round-half-up to whole degrees F
- Fee formula: `ceil(0.07 * n * P * (1-P) * 100) / 100`

### Calibration (`calibration/calibrator.py`)
- Monotone decreasing isotonic regression: higher frac_in -> lower P(YES)
- Walk-forward expanding window validation (no look-ahead bias)
- Bootstrap 95% CI (n=1000)
- Bucket-conditioned variant: per-price-bucket separate isotonic maps
- Drift monitoring: rolling 30/60/90-day windows with city and bucket alerts

### Station Registry (`stations/registry.py`)
- 20 cities with exact Kalshi settlement station metadata
- Fields: city, series (Kalshi ticker prefix), ICAO, lat, lon, IANA timezone
- Settlement convention: LOCAL STANDARD TIME midnight-to-midnight

### Execution Layer (`execution/`)
- `OrderIntent`: immutable snapshot of execution intention
- `QuoteSnapshot`: frozen orderbook state at intent creation
- `ScoreSnapshot`: frozen scoring state (frac_in, ensemble stats)
- `OrderExecutor`: orchestrates checks -> submission -> verification; never raises
- `ExecutionLogger`: structured JSONL logging (intents, orders, cycles)
- `OrderStateMachine`: CREATED -> SUBMITTED -> FILLED/REJECTED/FAILED
- 8 market checks: freshness, two-sided, no crossed, spread, price sanity, size, balance, dedup

## Sizing Research

Walk-forward sizing comparison tested 16 strategies. Results:

| Strategy | Sharpe | Max DD | Notes |
|----------|--------|--------|-------|
| Fixed $50 | 4.896 | 8.6% | **Production choice** -- simple, no p_no estimation needed |
| Quarter-Kelly | 4.892 | 8.8% | Near-identical to fixed (p_no ~0.94-1.00 → Kelly fraction irrelevant) |
| Proportional 5% | 4.401 | 12.3% | Compounding risk, no advantage |

Fixed notional wins: same risk-adjusted return as Kelly, simpler, no probability estimation, no compounding risk.

## Deployment

### Prerequisites
- WSL (Ubuntu) -- never run on Windows directly (pandas/numpy DLL scanning hangs)
- Python 3.11+
- Kalshi API key pair (RSA-PSS)

### Installation
```bash
cd /mnt/c/Users/giaco/projects/universal-weather-alpha-max
python3 -m venv .wsl_venv
source .wsl_venv/bin/activate
pip install -e '.[dev]'
```

### Running
```bash
# Dry run (full pipeline, no orders)
python scripts/run_daemon.py --bankroll 708

# Live trading
python scripts/run_daemon.py --bankroll 708 --live

# Kill daemon remotely
python scripts/run_daemon.py --bankroll 0 --kill

# Reset state
python scripts/run_daemon.py --bankroll 0 --reset

# Check status
python scripts/run_daemon.py --bankroll 0 --status

# Background with logging
nohup python scripts/run_daemon.py --bankroll 708 --live 2>&1 | tee data/daemon/daemon.log &
```

### Configuration
- API keys: `.env` file (KALSHI_API_KEY_ID, KALSHI_PRIVATE_KEY_PATH)
- Trading keys: loaded from predmarket `.env` fallback (KALSHI_TRADING_KEY_PATH)
- Strategy params: `config/remediated.py` (RemediatedConfig dataclass)
- Deployment modes: REPLAY, SHADOW, MICRO_LIVE, LIVE

## What Is Deprecated

- `kde_edge` ranking (anti-predictive on real ensemble data)
- Pseudo-ensemble machinery (from predmarket)
- Lambda shrinkage scoring path (from predmarket hierarchical reliability)
- All code from the old canonical predmarket signal path
- Kelly-by-tier sizing (replaced by fixed notional)

## Key Research Findings

1. **Structural NO premium**: ~+1.5c/contract across all cities/seasons
2. **`frac_in` captures genuine alpha**: Ensemble underdispersion creates systematic overpricing of YES
3. **`kde_edge` is anti-predictive**: Within city-dates on real ensemble data
4. **V3 interpolation**: Reduces extraction cold bias by 0.15-0.47 F per city
5. **Fixed notional > Kelly**: No compounding risk, simpler, same risk-adjusted return
6. **NO massively outperforms YES**: NO slope 0.998, YES slope 0.307 (from predmarket research)
7. **Walk-forward city exclusion**: Boston and Phoenix have negative OOS PnL
