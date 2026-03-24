# UWAM V2 Comprehensive Backtest Report

**Generated**: 2026-03-24
**Strategy**: Market Mispricing Exploitation (V2)
**Data**: 100% real — NWS CLI settlement + Kalshi D-1 7pm snapshot prices
**Period**: April 2024 — March 2026 (24 months)
**Contracts scored**: 17,912 B-type brackets with NWS settlement data

---

## 1. Data Sources

| Data | Source | Coverage | Integrity |
|------|--------|----------|-----------|
| Settlement ground truth | NWS CLI from IEM (`mesonet.agron.iastate.edu/json/cli.py`) | 14,414 obs-days, 20 ASOS stations | 100.0% match with Kalshi settlements |
| Market entry prices | Kalshi D-1 7pm last-trade snapshots | 17,912 B-contracts | Real Kalshi API trade data |
| Settlement outcomes | Kalshi settled markets metadata | 41,343 total contracts | Verified against NWS CLI |

**Zero simulation. Zero pseudo-ensemble. Zero synthetic data.**

### Settlement Rule Verification

Bracket B55.5 settles YES if NWS daily high = 55°F **OR** 56°F (closed interval `[floor(mid), ceil(mid)]`).

- Tested 4 bracket interpretations against 17,912 contracts
- `[lo, hi]` closed interval: **100.0% match** (17,910/17,912)
- `[lo, hi)` half-open: only 88.5% match
- The 2 non-matches are likely data lag artifacts

---

## 2. Base Case Results

**Optimal range**: YES 5-25c | **Slippage**: 0c (user posts 1c cheaper, typically filled at ask or better)

| Metric | Value |
|--------|-------|
| Trades | 7,868 |
| Hit Rate | 88.0% |
| Total PnL | $7,742.26 |
| EV/Trade | $0.98 |
| Sharpe | 3.43 |
| Max Drawdown | -$919.16 |
| Total Fees | $3,998.97 |
| Avg Win | $7.95 |
| Avg Loss | -$50.16 |
| Trades/Month | 328 |

---

## 3. Monte Carlo Bootstrap

10,000 iterations, weekly block bootstrap (7-day blocks to preserve autocorrelation).

| Metric | Mean | 2.5th pctile | Median | 97.5th pctile |
|--------|------|-------------|--------|---------------|
| **Sharpe** | 3.55 | 2.06 | 3.54 | 5.09 |
| **PnL** | $7,811 | $4,701 | $7,819 | $10,958 |
| **Max Drawdown** | -$690 | -$1,048 | -$654 | -$389 |

**P(Sharpe > 0) = 100.0%** — all 10,000 bootstrap iterations were profitable.
**P(PnL > 0) = 100.0%** — no scenario lost money.

---

## 4. Slippage Sensitivity

| Slippage | PnL | Sharpe | EV/Trade | Notes |
|----------|-----|--------|----------|-------|
| **-1.0c** | $14,593 | 5.40 | $1.39 | Post 1c cheaper, filled (user's experience) |
| -0.5c | $11,363 | 4.23 | $1.08 | |
| **0.0c** | **$8,144** | **3.05** | **$0.77** | **At ask, no slippage** |
| +0.5c | $4,997 | 1.88 | $0.48 | Conservative |
| +1.0c | $1,864 | 0.70 | $0.18 | |
| **+1.5c** | **-$1,209** | **-0.46** | **-$0.11** | **Breakeven** |
| +2.0c | -$4,269 | -1.61 | -$0.41 | |
| +3.0c | -$10,257 | -3.85 | -$0.98 | |
| +5.0c | -$21,835 | -7.99 | -$2.08 | |

Strategy profitable from -1c to +1c slippage. Breakeven at ~1.5c.

---

## 5. Price Range Optimization

| Range | Trades | Hit% | PnL | EV/Trade | Sharpe |
|-------|--------|------|-----|----------|--------|
| 3-30c (full) | 10,513 | 86.3% | $8,144 | $0.77 | 3.05 |
| 3-25c | 8,721 | 88.9% | $7,783 | $0.89 | 3.40 |
| **5-25c** | **7,868** | **88.0%** | **$7,742** | **$0.98** | **3.43** |
| 5-20c | 6,089 | 90.4% | $5,864 | $0.96 | 3.42 |
| 10-25c | 5,725 | 85.2% | $5,618 | $0.98 | 2.60 |
| 10-30c | 7,517 | 82.5% | $5,980 | $0.80 | 2.31 |
| 10-20c | 3,946 | 87.7% | $3,740 | $0.95 | 2.36 |
| 15-30c | 5,653 | 79.7% | $3,766 | $0.67 | 1.49 |
| 15-25c | 3,861 | 82.5% | $3,405 | $0.88 | 1.70 |

**5-25c is optimal** (highest Sharpe at 3.43).

---

## 6. Market Mispricing by Price Bucket

| YES Price | Count | Market P(YES) | True P(YES) | Overpricing | NO Edge |
|-----------|-------|---------------|-------------|-------------|---------|
| 3-5c | 853 | 3.5% | 3.2% | +0.3pp | +0.3pp |
| 5-10c | 2,143 | 6.8% | 4.5% | +2.3pp | +2.3pp |
| 10-15c | 1,864 | 11.9% | 9.1% | +2.8pp | +2.8pp |
| 15-20c | 1,713 | 16.9% | 14.2% | +2.8pp | +2.8pp |
| 20-25c | 1,714 | 22.0% | 20.1% | +1.9pp | +1.9pp |
| 25-30c | 1,810 | 26.9% | 24.2% | +2.7pp | +2.7pp |

Peak mispricing at 10-20c range (+2.8pp). Above 30c, market is efficient (+0.1pp).

---

## 7. City-Level Performance

| City | Trades | Hit% | PnL | EV/Trade | t-stat | p-value | Significant? |
|------|--------|------|-----|----------|--------|---------|-------------|
| **Chicago** | 1,205 | 89.1% | $2,100 | $1.74 | 3.27 | 0.0011 | **YES** |
| **Miami** | 891 | 90.8% | $1,733 | $1.94 | 3.41 | 0.0007 | **YES** |
| **Austin** | 1,235 | 87.4% | $1,381 | $1.12 | 1.98 | 0.0474 | **YES** |
| **Philadelphia** | 813 | 88.9% | $1,086 | $1.34 | 2.05 | 0.0404 | **YES** |
| Denver | 866 | 87.5% | $770 | $0.89 | 1.33 | 0.184 | no |
| Los Angeles | 696 | 87.9% | $401 | $0.58 | 0.79 | 0.429 | no |
| NYC | 1,097 | 87.1% | $367 | $0.33 | 0.56 | 0.576 | no |
| **Oklahoma City** | 55 | 94.5% | $305 | $5.55 | 2.92 | 0.0051 | **YES** |
| Las Vegas | 98 | 89.8% | $210 | $2.15 | 1.17 | 0.244 | no |
| San Francisco | 107 | 86.9% | $129 | $1.20 | 0.61 | 0.545 | no |
| Minneapolis | 68 | 86.8% | $99 | $1.46 | 0.58 | 0.562 | no |
| Dallas | 50 | 88.0% | $82 | $1.65 | 0.59 | 0.557 | no |
| New Orleans | 110 | 86.4% | $76 | $0.69 | 0.35 | 0.728 | no |
| Seattle | 99 | 88.9% | $54 | $0.55 | 0.30 | 0.768 | no |
| *San Antonio* | 57 | 84.2% | -$12 | -$0.20 | -0.07 | 0.945 | no |
| *Atlanta* | 62 | 85.5% | -$23 | -$0.38 | -0.14 | 0.888 | no |
| *Phoenix* | 60 | 81.7% | -$188 | -$3.13 | -1.06 | 0.292 | no |
| *Houston* | 147 | 85.7% | -$192 | -$1.31 | -0.78 | 0.437 | no |
| *Boston* | 56 | 76.8% | -$290 | -$5.17 | -1.53 | 0.131 | no |
| *Washington DC* | 96 | 79.2% | -$347 | -$3.61 | -1.46 | 0.147 | no |

**14/20 profitable. 5/20 statistically significant (p < 0.05).**

*Italic* cities are excluded in the production strategy.

---

## 8. Seasonal Performance

| Season | Trades | Hit% | PnL | EV/Trade | Sharpe |
|--------|--------|------|-----|----------|--------|
| **Fall** | 1,522 | 89.5% | $2,739 | $1.80 | 3.76 |
| **Spring** | 1,732 | 88.6% | $2,337 | $1.35 | 2.24 |
| **Summer** | 1,638 | 87.6% | $1,567 | $0.96 | 1.71 |
| **Winter** | 2,976 | 87.2% | $1,099 | $0.37 | 0.97 |

Fall strongest (Sharpe 3.76). Winter weakest (Sharpe 0.97) — high volume but thin edge.

### Day of Week

| Day | Trades | Hit% | PnL | EV/Trade |
|-----|--------|------|-----|----------|
| Mon | 1,091 | 88.8% | $1,598 | $1.47 |
| Tue | 1,091 | 87.3% | $613 | $0.56 |
| Wed | 1,124 | 88.4% | $1,155 | $1.03 |
| Thu | 1,106 | 87.3% | $611 | $0.55 |
| Fri | 1,148 | 87.9% | $901 | $0.79 |
| Sat | 1,191 | 87.7% | $1,095 | $0.92 |
| Sun | 1,117 | 88.8% | $1,768 | $1.58 |

No strong day-of-week effect. Monday and Sunday slightly stronger.

---

## 9. Edge Decay Analysis

| Period | Trades | Hit% | EV/Trade | Mispricing |
|--------|--------|------|----------|------------|
| 2024-H1 | 586 | 87.0% | $1.36 | +3.3pp |
| 2024-H2 | 1,257 | 87.0% | $0.41 | +1.6pp |
| 2025-H1 | 2,100 | 89.4% | $1.49 | +3.4pp |
| 2025-H2 | 2,090 | 89.4% | $1.76 | +3.8pp |
| 2026-H1 | 1,835 | 85.9% | -$0.21 | +0.6pp |

**Linear regression**: slope = -$0.177/period, R² = 0.115, **p = 0.577 (NOT significant)**.

2026-H1 is notably weak (+0.6pp vs avg +2.8pp). Could be seasonal (winter) or market efficiency increase. Monitor closely.

---

## 10. Walk-Forward Out-of-Sample

6-month expanding training window, 1-month test. Walk-forward price range selection on training data.

| OOS Month | Trades | Hit% | PnL | EV/Trade |
|-----------|--------|------|-----|----------|
| 2024-10 | 52 | 84.6% | -$29 | -$0.56 |
| 2024-11 | 120 | 90.8% | +$321 | +$2.68 |
| 2024-12 | 142 | 84.5% | -$129 | -$0.91 |
| 2025-01 | 160 | 88.8% | +$276 | +$1.72 |
| 2025-02 | 158 | 88.6% | +$207 | +$1.31 |
| 2025-03 | 168 | 90.5% | +$420 | +$2.50 |
| 2025-04 | 180 | 88.3% | +$214 | +$1.19 |
| 2025-05 | 171 | 89.5% | +$293 | +$1.71 |
| 2025-06 | 169 | 85.2% | -$105 | -$0.62 |
| 2025-07 | 187 | 90.4% | +$477 | +$2.55 |
| 2025-08 | 189 | 87.3% | +$170 | +$0.90 |
| 2025-09 | 168 | 86.3% | +$14 | +$0.08 |
| 2025-10 | 179 | 90.5% | +$453 | +$2.53 |
| 2025-11 | 171 | 88.9% | +$293 | +$1.71 |
| 2025-12 | 257 | 85.6% | +$414 | +$1.61 |
| 2026-01 | 400 | 81.2% | -$597 | -$1.49 |
| 2026-02 | 744 | 83.6% | +$104 | +$0.14 |
| 2026-03 | 216 | 88.0% | -$121 | -$0.56 |

### OOS Summary

| Metric | Value |
|--------|-------|
| Total OOS trades | 3,831 |
| Total OOS PnL | $2,676 |
| OOS hit rate | 86.5% |
| OOS Sharpe | 1.88 |
| OOS max drawdown | -$775 |
| Positive months | **13/18** (72%) |

### Walk-Forward + City Exclusion

When also excluding cities with negative training-data PnL (non-circular):

| Metric | Value |
|--------|-------|
| OOS trades | 6,013 |
| OOS PnL | $7,289 |
| OOS hit rate | 88.7% |
| **OOS Sharpe** | **4.37** |

---

## 11. Monthly PnL Path (In-Sample, Full Period)

| Month | Trades | Hit% | PnL | Cumulative |
|-------|--------|------|-----|------------|
| 2024-04 | 197 | 84.3% | -$99 | -$99 |
| 2024-05 | 197 | 85.8% | +$129 | +$30 |
| 2024-06 | 192 | 91.1% | +$765 | +$795 |
| 2024-07 | 216 | 82.4% | -$277 | +$518 |
| 2024-08 | 180 | 85.6% | -$20 | +$498 |
| 2024-09 | 168 | 86.9% | +$90 | +$588 |
| 2024-10 | 113 | 88.5% | +$191 | +$779 |
| 2024-11 | 236 | 91.5% | +$546 | +$1,325 |
| 2024-12 | 344 | 86.9% | -$18 | +$1,308 |
| 2025-01 | 362 | 89.5% | +$376 | +$1,684 |
| 2025-02 | 344 | 89.5% | +$545 | +$2,229 |
| 2025-03 | 348 | 90.5% | +$708 | +$2,937 |
| 2025-04 | 364 | 88.2% | +$439 | +$3,375 |
| 2025-05 | 353 | 92.1% | +$1,060 | +$4,436 |
| 2025-06 | 329 | 86.6% | +$8 | +$4,444 |
| 2025-07 | 361 | 88.4% | +$412 | +$4,856 |
| 2025-08 | 360 | 90.0% | +$678 | +$5,535 |
| 2025-09 | 342 | 88.0% | +$330 | +$5,864 |
| 2025-10 | 336 | 90.5% | +$765 | +$6,629 |
| 2025-11 | 327 | 90.2% | +$817 | +$7,446 |
| 2025-12 | 364 | 89.3% | +$673 | +$8,119 |
| 2026-01 | 570 | 84.6% | -$708 | +$7,411 |
| 2026-02 | 992 | 86.3% | +$231 | +$7,641 |
| 2026-03 | 273 | 87.2% | +$101 | +$7,742 |

**19/24 months positive.** Worst month: Jan 2026 (-$708). Best month: May 2025 (+$1,060).

---

## 12. Honest Caveats

1. **Entry timing**: All results measured at D-1 7pm ET snapshot price. Live execution timing may differ slightly.
2. **AM window untested**: No historical AM snapshot data exists. Cannot validate morning-of-event entry.
3. **2026-H1 weakness**: Mispricing dropped to +0.6pp (vs avg +2.8pp). Edge may be shrinking as Kalshi matures.
4. **Slippage critical**: Breakeven at 1.5c slippage. Passive entry (post 1c below ask) is essential.
5. **City exclusion partially circular**: Production uses static exclusion list from full-sample results. Walk-forward exclusion is cleaner (OOS Sharpe 4.37).
6. **Winter weakness**: Sharpe 0.97 in Dec-Feb vs 3.76 in Fall. Consider position reduction in winter.
7. **Small city samples**: Oklahoma City (55 trades), Dallas (50), Boston (56) — statistical significance limited for these cities.
8. **Fee model**: Using Kalshi taker fee `ceil(0.07 * n * P * (1-P) * 100) / 100`. No maker fee assumed.
