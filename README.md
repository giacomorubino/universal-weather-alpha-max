# Universal Weather Alpha Max (UWAM)

Automated Kalshi daily high-temperature trading system exploiting systematic YES overpricing in bracket contracts.

## Strategy V2 — Market Mispricing (March 2026)

### Core Parameters

| Parameter | Value | Source |
|-----------|-------|--------|
| **Signal** | Market mispricing (YES overpriced 2-3pp) | NWS CLI validated, 100% real data |
| **Universe** | B-brackets, YES 5-25c | Walk-forward optimal range |
| **Side** | NO only | 88.0% hit rate |
| **Sizing** | Fixed $50/trade | Robust to slippage |
| **City exclusion** | Walk-forward (excl ~6 negative-PnL cities) | Non-circular, expanding window |
| **Daily cap** | $500 notional | ~10-15 trades/day |
| **City cap** | $200/city/day | Diversification |
| **Entry** | NO ask - 1c (passive) | Fill at ask or better |
| **Window** | PM (5-7pm ET, tomorrow's contracts) | Backtest validated |

### Why It Works

Kalshi weather bracket markets systematically overprice YES contracts in the 5-25c range:

| YES Price | Market P(YES) | Actual P(YES) | Overpricing |
|-----------|---------------|---------------|-------------|
| 3-5c | 3.5% | 3.2% | +0.3pp |
| 5-10c | 6.8% | 4.5% | +2.3pp |
| 10-15c | 11.9% | 9.1% | +2.8pp |
| 15-20c | 16.9% | 14.2% | +2.8pp |
| 20-25c | 22.0% | 20.1% | +1.9pp |
| 25-30c | 26.9% | 24.2% | +2.7pp |
| 30-40c | 34.3% | 34.2% | +0.1pp |

Above 30c, the market is efficient. Below 5c, the edge is too small. The 5-25c range captures the mispricing sweet spot.

**No ensemble model required.** No ECMWF data, no frac_in, no calibration. Pure structural mispricing.

---

## Backtest Results (100% Real Data)

### Data Sources — All Real, Zero Simulation

| Data | Source | Coverage | Verified |
|------|--------|----------|----------|
| **Settlement ground truth** | NWS CLI from IEM (`mesonet.agron.iastate.edu/json/cli.py`) | 14,414 obs-days, 20 cities | 100.0% match with Kalshi |
| **Market prices** | Kalshi D-1 7pm last-trade snapshots | 17,912 B-contracts | Real API data |
| **Settlement outcomes** | Kalshi settled markets | 41,343 total contracts | NWS-verified |
| **Pseudo-ensemble** | NOT USED in V2 | — | — |

### Settlement Rule (Critical)

Bracket B55.5 settles YES if NWS daily high is 55°F **OR** 56°F:
```
YES if nws_high == floor(midpoint) OR nws_high == ceil(midpoint)
```
This is a **closed interval** `[lo, hi]`. The NWS daily high comes from the CLI product, already rounded to whole °F using round-half-up.

### Base Case Performance (5-25c range, 0c slippage)

| Metric | In-Sample | OOS (Walk-Forward) | OOS + City Exclusion |
|--------|-----------|-------------------|---------------------|
| **Trades** | 7,868 | 3,831 | 6,013 |
| **Hit Rate** | 88.0% | 86.5% | 88.7% |
| **Total PnL** | $7,742 | $2,676 | $7,289 |
| **EV/Trade** | $0.98 | $0.70 | $1.21 |
| **Sharpe** | 3.43 | 1.88 | 4.37 |
| **Max Drawdown** | -$919 | -$775 | — |

### Monte Carlo Bootstrap (10,000 iterations, weekly blocks)

| Metric | Mean | 2.5th pctile | 97.5th pctile |
|--------|------|-------------|---------------|
| **Sharpe** | 3.55 | 2.06 | 5.09 |
| **PnL** | $7,811 | $4,701 | $10,958 |
| **Max Drawdown** | -$690 | -$1,048 | -$389 |
| **P(profitable)** | **100.0%** | — | — |

### Slippage Sensitivity

| Slippage | PnL | Sharpe | Notes |
|----------|-----|--------|-------|
| **-1.0c** (post 1c cheaper, filled) | $14,593 | 5.40 | Best case — user reports this is common |
| -0.5c | $11,363 | 4.23 | |
| **0.0c** (at ask) | **$8,144** | **3.05** | Base case |
| +0.5c | $4,997 | 1.88 | Conservative |
| +1.0c | $1,864 | 0.70 | |
| +1.5c | -$1,209 | -0.46 | **Breakeven** |
| +2.0c | -$4,269 | -1.61 | |

Strategy is profitable from -1c to +1c slippage. Breakeven at ~1.5c.

### Price Range Optimization

| Range | Trades | Hit% | PnL | EV/Trd | Sharpe |
|-------|--------|------|-----|--------|--------|
| 3-30c (full) | 10,513 | 86.3% | $8,144 | $0.77 | 3.05 |
| 3-25c | 8,721 | 88.9% | $7,783 | $0.89 | 3.40 |
| **5-25c** | **7,868** | **88.0%** | **$7,742** | **$0.98** | **3.43** |
| 5-20c | 6,089 | 90.4% | $5,864 | $0.96 | 3.42 |
| 10-25c | 5,725 | 85.2% | $5,618 | $0.98 | 2.60 |
| 10-30c | 7,517 | 82.5% | $5,980 | $0.80 | 2.31 |

5-25c is optimal (highest Sharpe). Narrower ranges trade volume for slight hit rate improvement.

### City-Level Performance (Statistically Significant)

| City | Trades | Hit% | PnL | EV/Trd | t-stat | p-value | Sig? |
|------|--------|------|-----|--------|--------|---------|------|
| Chicago | 1,205 | 89.1% | $2,100 | $1.74 | 3.27 | 0.001 | **YES** |
| Miami | 891 | 90.8% | $1,733 | $1.94 | 3.41 | 0.001 | **YES** |
| Austin | 1,235 | 87.4% | $1,381 | $1.12 | 1.98 | 0.047 | **YES** |
| Philadelphia | 813 | 88.9% | $1,086 | $1.34 | 2.05 | 0.040 | **YES** |
| Oklahoma City | 55 | 94.5% | $305 | $5.55 | 2.92 | 0.005 | **YES** |
| Denver | 866 | 87.5% | $770 | $0.89 | 1.33 | 0.184 | no |
| Los Angeles | 696 | 87.9% | $401 | $0.58 | 0.79 | 0.429 | no |
| NYC | 1,097 | 87.1% | $367 | $0.33 | 0.56 | 0.576 | no |

**Negative PnL cities** (excluded in walk-forward): Boston (-$290), Washington DC (-$347), Phoenix (-$188), Houston (-$192), Atlanta (-$23), San Antonio (-$12)

14/20 cities profitable. 5/20 statistically significant at p < 0.05.

### Seasonal Performance

| Season | Trades | Hit% | PnL | EV/Trade | Sharpe |
|--------|--------|------|-----|----------|--------|
| **Fall** | 1,522 | 89.5% | $2,739 | $1.80 | 3.76 |
| **Spring** | 1,732 | 88.6% | $2,337 | $1.35 | 2.24 |
| **Summer** | 1,638 | 87.6% | $1,567 | $0.96 | 1.71 |
| **Winter** | 2,976 | 87.2% | $1,099 | $0.37 | 0.97 |

Fall is strongest (Sharpe 3.76). Winter is weakest (Sharpe 0.97) — higher volume but thinner edge.

### Edge Decay Analysis

| Period | Trades | Hit% | EV/Trade | Mispricing |
|--------|--------|------|----------|------------|
| 2024-H1 | 586 | 87.0% | $1.36 | +3.3pp |
| 2024-H2 | 1,257 | 87.0% | $0.41 | +1.6pp |
| 2025-H1 | 2,100 | 89.4% | $1.49 | +3.4pp |
| 2025-H2 | 2,090 | 89.4% | $1.76 | +3.8pp |
| 2026-H1 | 1,835 | 85.9% | -$0.21 | +0.6pp |

Edge decay regression: slope = -$0.177/period, **NOT statistically significant** (p = 0.577). But 2026-H1 is notably weak (+0.6pp mispricing vs avg +2.8pp). Monitor closely.

### Walk-Forward OOS Monthly Path

| Month | Trades | Hit% | PnL |
|-------|--------|------|-----|
| 2024-10 | 52 | 84.6% | -$29 |
| 2024-11 | 120 | 90.8% | +$321 |
| 2024-12 | 142 | 84.5% | -$129 |
| 2025-01 | 160 | 88.8% | +$276 |
| 2025-02 | 158 | 88.6% | +$207 |
| 2025-03 | 168 | 90.5% | +$420 |
| 2025-04 | 180 | 88.3% | +$214 |
| 2025-05 | 171 | 89.5% | +$293 |
| 2025-06 | 169 | 85.2% | -$105 |
| 2025-07 | 187 | 90.4% | +$477 |
| 2025-08 | 189 | 87.3% | +$170 |
| 2025-09 | 168 | 86.3% | +$14 |
| 2025-10 | 179 | 90.5% | +$453 |
| 2025-11 | 171 | 88.9% | +$293 |
| 2025-12 | 257 | 85.6% | +$414 |
| 2026-01 | 400 | 81.2% | -$597 |
| 2026-02 | 744 | 83.6% | +$104 |
| 2026-03 | 216 | 88.0% | -$121 |

**13/18 OOS months positive.** Negative months: Oct 2024, Dec 2024, Jun 2025, Jan 2026, Mar 2026.

---

## Trading Window

### PM Window (Validated)

The backtest uses **D-1 7pm ET snapshot prices** — the last trade before 7:00 PM Eastern on the day before the event. All performance numbers above are measured at this entry timing.

| Window | Time (ET) | Targets | Status |
|--------|-----------|---------|--------|
| **PM** | 5:00-7:00 PM | Tomorrow's contracts | **VALIDATED** — Sharpe 3.43 |
| AM | 4:30-8:00 AM | Today's contracts | NOT TESTED — no AM snapshot data exists |

**Why PM**: the backtest validated PM-window entry. We don't have historical AM snapshot prices to test the AM window. The existing `last_price` field is all zeros in our tradeable universe, so we cannot approximate AM pricing from historical data. A proper AM test requires collecting AM snapshots going forward.

### Entry Mechanics

Post at **NO ask - 1c** (passive, 1c below live ask). This gives:
- If filled at posted price: effective -1c slippage → Sharpe 5.40
- If filled at ask: effective 0c slippage → Sharpe 3.05
- Reality is between these — typically closer to 0c based on live experience

---

## Running UWAM V2

### Prerequisites
- WSL (Ubuntu) — never run Python on Windows directly
- Python 3.11+ (uses predmarket's .wsl_venv)
- Kalshi API key pair (RSA-PSS)

### Commands

```bash
# Show signals (dry run — default, safe)
wsl bash -c "cd /mnt/c/Users/giaco/projects/universal-weather-alpha-max && \
  source /mnt/c/Users/giaco/projects/predmarket/.wsl_venv/bin/activate && \
  KALSHI_PRIVATE_KEY_PATH=/mnt/c/Users/giaco/OneDrive/Desktop/kalshi_read_only.key \
  python3 scripts/run_uwam_signal.py"

# Execute live orders
python3 scripts/run_uwam_signal.py --live

# Reconcile settled trades with NWS CLI
python3 scripts/run_uwam_signal.py --reconcile

# Target a specific date
python3 scripts/run_uwam_signal.py --target 2026-03-26

# Run comprehensive backtest
python3 scripts/comprehensive_backtest.py

# Collect NWS CLI settlement data
python3 scripts/collect_nws_cli.py
```

### Signal Output Example

```
  UWAM V2 — MARKET MISPRICING SIGNAL
  Mode: DRY RUN
  Strategy: B-brackets, YES 5-25c, NO side, $50 notional, passive -1c

    # Ticker                               City          YES    NO  Qty     Cost   Action
    1 KXHIGHTSEA-26MAR25-B51.5             Seattle        25c   74c   67 $  49.58 DRY RUN
    2 KXHIGHTMIN-26MAR25-B69.5             Minneapolis    24c   75c   66 $  49.50 DRY RUN
    3 KXHIGHTOKC-26MAR25-B93.5             Oklahoma City  24c   75c   66 $  49.50 DRY RUN
    ...
```

---

## V2 Architecture

### Active Modules (used by V2)

```
src/uwam/
  config/env.py          Environment/API loading
  data/kalshi_client.py  Kalshi API (orders, positions, balance)
  data/market_discovery  Contract discovery
  contracts/semantics    Settlement rules
  stations/registry      20-city metadata (ICAO, lat/lon, tz)
  execution/             Order placement + safety checks
  risk/sizing            Fixed $50 notional
  risk/limits            Daily/city caps
  daemon/                Trading loop, scheduler, state
  metrics/core           Sharpe, PnL analytics
```

### Legacy Modules (V1 only — see LEGACY.md)

```
  forecasts/        LEGACY — ECMWF ensemble fetching (V2 needs no model)
  features/         LEGACY — frac_in geometry (V2 uses price filter)
  calibration/      LEGACY — Isotonic regression (V2 doesn't estimate probabilities)
  premium/          LEGACY — Multi-model disagreement (V2 needs no forecasts)
  active/           LEGACY — Intraday position management (V2 is entry-only)
  replay/           LEGACY — Old replay engines (replaced by comprehensive_backtest.py)
  signals/scorer    LEGACY — frac_in scoring (V2 uses price-only universe)
```

### V2 Scripts

| Script | Purpose |
|--------|---------|
| `scripts/run_uwam_signal.py` | **Production runner** — discover, filter, execute, log |
| `scripts/comprehensive_backtest.py` | Full backtest with Monte Carlo, seasonal, slippage |
| `scripts/collect_nws_cli.py` | NWS CLI settlement data collector |
| `scripts/am_window_analysis.py` | AM vs PM window analysis |

---

## Data Directory

```
data/
  nws_cli/                    NWS CLI settlement data (14,414 obs-days, 20 ASOS stations)
  comprehensive_backtest/     Backtest results JSON
  live_v2/                    Live trade log (trades.jsonl)
  observations_complete/      Open-Meteo archive obs (for cross-validation)
  visual_crossing/            Visual Crossing historical data
```

---

## V1 History (Deprecated)

The original V1 strategy used ECMWF 51-member ensemble `frac_in >= 0.55` as a filter. Investigation (March 2026) revealed:

1. **Pseudo-ensemble problem**: The historical backtest was built on synthetic data — `N(0, 1.5°F)` Gaussian noise added to deterministic forecasts, NOT real ECMWF ensemble members
2. **frac_in filtering removed 99.5% of profitable trades**: Only 52 of 10,341 tradeable contracts passed frac_in >= 0.55 on pseudo-ensemble
3. **Marginal incremental value**: frac_in added +9.8pp hit rate on those 52 trades, but the 10,000+ excluded trades were also profitable at 86.3% hit rate
4. **Live-backtest gap**: Real ECMWF ensemble produces frac_in >= 0.55 routinely (different spread properties from pseudo-ensemble), generating different trade populations than backtest
5. **Edge source misidentified**: The edge is market mispricing (YES overpriced by 2-3pp), not ensemble underdispersion per se

V2 simplified to pure market mispricing exploitation, eliminating the ensemble dependency entirely.

---

## Honest Caveats

1. **Entry timing**: All results measured at D-1 7pm snapshot. Live execution timing may differ
2. **Market evolution**: 2026-H1 shows weaker mispricing (+0.6pp vs avg +2.8pp). Edge may be shrinking
3. **Slippage matters**: Strategy breaks even at ~1.5c slippage. Passive entry (post 1c cheaper) is critical
4. **City concentration**: 5 cities drive most of the PnL. Excluding negative cities is important but introduces data-mining risk
5. **Winter is weak**: Sharpe 0.97 vs Fall's 3.76. Consider reducing allocation in Dec-Feb
6. **No AM window data**: Cannot validate morning entry. PM window is the only tested timing
7. **NWS CLI is authoritative**: 100.0% match with Kalshi settlements. This is the real ground truth
