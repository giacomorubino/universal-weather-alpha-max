# UWAM Deep Quantitative Audit Report

**Date**: 2026-03-21
**Data range**: 2024-04-01 to 2026-03-07 (700 dates, 19 cities)
**Universe**: 9,711 scored B-contracts with YES 3-30c, 1,096 daemon trades

---

## Executive Summary

The UWAM daemon strategy exploits systematic ECMWF ensemble underdispersion to buy NO contracts on Kalshi 2-degree temperature brackets. The thesis is confirmed: ensemble spread averages 0.56x the realized forecast error across cities, creating a persistent, physics-based edge.

**What works:**
- frac_in genuinely predicts higher NO win rates (monotonically declining YES rate from 15.8% to 4.2% across most buckets)
- Walk-forward: 18/21 months positive, all 5 backtest folds positive Sharpe
- Robust to 6.6c slippage before breakeven (base case uses 0.5c)
- Strategy remains profitable after removing best city

**What is concerning:**
- Only 6/17 cities are individually statistically significant at p < 0.05
- 4 cities have negative PnL (Boston -$479, Dallas -$231, Phoenix -$109, San Francisco -$75)
- Top 3 cities (Miami, Philadelphia, Austin) account for 72.8% of total PnL
- Information coefficient (rank correlation frac_in vs NO return) is small: rho = 0.065
- The 0.90-1.00 frac_in bucket breaks monotonicity (12.5% YES rate, n=24)
- Maximum drawdown of $747.58 is 106% of the $708 starting bankroll

---

## 1. Settlement Window DST Bug

**Status**: BUG CONFIRMED, impact LOW

**The bug**: `tmax_extractor.py` (line 75-77) constructs the settlement window using `datetime(year, month, day, tzinfo=local_tz)`, which gives clock midnight during DST. Kalshi settles on Local Standard Time (LST) midnight-to-midnight.

**Mechanics during DST**:
- Extractor window: midnight CDT to 23:59 CDT
- Correct window: midnight CST to 23:59 CST
- In LST terms: extractor runs 11 PM (prev day) to 10:59 PM (target day)
- Net: includes 1 wrong hour (11 PM previous day LST), excludes 1 correct hour (11 PM - midnight target day LST)

**Scale**: 53.8% of city-date pairs (2,382 / 4,426) fall during DST. Phoenix is exempt.

**Impact assessment**: LOW. Daily temperature maxima occur at 2-5 PM local time. The 1-hour boundary shift at 11 PM almost never changes the computed daily max. Estimated probability of material impact: ~1-2% of DST observations, which would be <1% of all observations.

**Backtest consistency**: SELF-CONSISTENT. The parquet ensemble data was extracted with the same Open-Meteo timezone parameter, so both backtest and live code have the same 1-hour shift. The bug does not inflate backtest results.

**Note**: The `settlement_window.py` module correctly computes LST midnight-to-midnight boundaries. The bug is only in `tmax_extractor.py` which independently computes its own window.

**Files**: `src/uwam/forecasts/tmax_extractor.py:75-77`, `src/uwam/contracts/settlement_window.py`

---

## 2. frac_in Statistical Validity

### Bucket Analysis: Actual YES Settlement Rate by frac_in

| frac_in Bucket | N     | YES Rate | NO Rate | Avg YES Price |
|----------------|-------|----------|---------|---------------|
| 0.00 - 0.10    | 4,670 | 15.8%    | 84.2%   | $0.158        |
| 0.10 - 0.20    | 1,221 | 14.8%    | 85.2%   | $0.171        |
| 0.20 - 0.30    | 1,120 | 13.4%    | 86.6%   | $0.168        |
| 0.30 - 0.40    | 893   | 12.4%    | 87.6%   | $0.171        |
| 0.40 - 0.50    | 711   | 12.7%    | 87.3%   | $0.166        |
| 0.50 - 0.60    | 453   | 9.3%     | 90.7%   | $0.157        |
| 0.60 - 0.70    | 325   | 8.9%     | 91.1%   | $0.149        |
| 0.70 - 0.80    | 198   | 7.1%     | 92.9%   | $0.141        |
| 0.80 - 0.90    | 96    | 4.2%     | 95.8%   | $0.137        |
| 0.90 - 1.00    | 24    | 12.5%    | 87.5%   | $0.160        |

**Monotonicity**: NOT strictly monotone. The 0.90-1.00 bucket (n=24) breaks the pattern at 12.5% YES rate, but this is a tiny sample. Excluding that bucket, the relationship is cleanly monotone from 15.8% down to 4.2%.

**Information coefficient**: Spearman rho(frac_in, NO return) = 0.065, p = 1.3e-10. This is statistically significant but economically small. frac_in explains very little of the return variance.

**Price proxy check**: Spearman rho(frac_in, YES price) = 0.023, p = 0.02. frac_in is NOT a proxy for cheap contracts. It provides independent information.

**Key insight**: The YES rate ranges from 15.8% (low frac_in) to 4.2% (high frac_in) across the YES < 30c universe. But even at frac_in = 0.00-0.10, the NO hit rate is already 84.2%. The frac_in filter adds only 6-12 percentage points to the NO hit rate. The bulk of the "edge" comes from the universe selection (YES < 30c contracts already have high NO hit rates by construction).

---

## 3. Price-Conditioned Analysis

The critical question: does frac_in add value *beyond* what the YES price already tells you?

| Price Bucket | Filter     | N     | NO Hit% | Avg NO Return | Incremental Hit | Incremental Return |
|-------------|------------|-------|---------|---------------|-----------------|-------------------|
| YES < 10c   | All        | 2,662 | 95.9%   | +$0.0185      | --              | --                |
| YES < 10c   | frac>=0.50 | 334   | 97.3%   | +$0.0329      | +1.4%           | +$0.0143          |
| YES 10-20c  | All        | 3,317 | 88.2%   | +$0.0254      | --              | --                |
| YES 10-20c  | frac>=0.50 | 423   | 93.1%   | +$0.0726      | +5.0%           | +$0.0473          |
| YES 20-30c  | All        | 3,327 | 77.7%   | +$0.0220      | --              | --                |
| YES 20-30c  | frac>=0.50 | 305   | 84.6%   | +$0.0904      | +6.9%           | +$0.0683          |

**Verdict**: frac_in DOES add value beyond price, with the largest incremental improvement in the 20-30c bucket (+6.9% hit rate, +$0.068 return per contract). In the cheapest contracts (< 10c), the improvement is minimal (+1.4%), because those contracts already have extremely high NO hit rates.

**Important**: the incremental NO return per contract improves from $0.014 to $0.068 as YES price increases. This means frac_in is most useful for the more expensive (and higher-risk) contracts.

---

## 4. City Heterogeneity

| City           | N Trades | Hit Rate | Total PnL   | EV/Trade | t-stat | p-value | Significant? |
|----------------|----------|----------|-------------|----------|--------|---------|-------------|
| Austin         | 113      | 92.9%    | +$1,331.68  | $11.78   | 4.07   | 0.0001  | YES         |
| Miami          | 248      | 98.0%    | +$2,156.54  | $8.70    | 8.52   | <0.0001 | YES         |
| Philadelphia   | 117      | 96.6%    | +$1,356.05  | $11.59   | 5.04   | <0.0001 | YES         |
| Los Angeles    | 132      | 93.9%    | +$797.02    | $6.04    | 2.25   | 0.026   | YES         |
| Las Vegas      | 7        | 100.0%   | +$141.49    | $20.21   | 3.85   | 0.009   | YES         |
| Minneapolis    | 3        | 100.0%   | +$148.19    | $49.40   | 21.48  | 0.002   | YES         |
| Denver         | 102      | 86.3%    | +$507.62    | $4.98    | 1.26   | 0.209   | no          |
| NYC            | 112      | 90.2%    | +$454.78    | $4.06    | 1.22   | 0.224   | no          |
| Chicago        | 136      | 86.0%    | +$256.84    | $1.89    | 0.61   | 0.545   | no          |
| Houston        | 38       | 89.5%    | +$228.17    | $6.00    | 1.11   | 0.274   | no          |
| Washington     | 8        | 87.5%    | +$127.86    | $15.98   | 0.65   | 0.538   | no          |
| Seattle        | 12       | 83.3%    | +$27.87     | $2.32    | 0.11   | 0.916   | no          |
| Atlanta        | 13       | 84.6%    | +$19.00     | $1.46    | 0.08   | 0.940   | no          |
| **San Francisco** | 28   | 82.1%    | **-$75.46** | -$2.70   | -0.20  | 0.846   | no          |
| **Phoenix**    | 14       | 78.6%    | **-$109.47**| -$7.82   | -0.37  | 0.717   | no          |
| **Dallas**     | 4        | 50.0%    | **-$231.14**| -$57.78  | -1.05  | 0.371   | no          |
| **Boston**     | 9        | 55.6%    | **-$478.62**| -$53.18  | -1.69  | 0.130   | no          |

**Key findings**:
- Only 6 of 17 active cities have statistically significant positive edge (p < 0.05)
- 4 cities have negative PnL, though none are significantly negative
- Las Vegas (n=7) and Minneapolis (n=3) are "significant" but with tiny sample sizes -- this is meaningless
- The strategy is NOT uniformly profitable across cities. It works best in warm/coastal cities with stable weather (Miami, Austin, Philadelphia, Los Angeles)
- High-variability inland cities (Boston, Denver, Chicago, Dallas) show weaker performance

---

## 5. Temporal Stability

### Seasonal Breakdown

| Season | N Trades | Hit Rate | Total PnL   | EV/Trade |
|--------|----------|----------|-------------|----------|
| Winter | 475      | 90.3%    | +$2,593.45  | $5.46    |
| Spring | 199      | 95.0%    | +$1,514.96  | $7.61    |
| Summer | 135      | 90.4%    | +$396.79    | $2.94    |
| Fall   | 287      | 92.0%    | +$2,153.26  | $7.50    |

**Summer is the weakest season** at $2.94 EV/trade (vs $7.61 in Spring). This makes physical sense: summer forecast errors are lower (less ensemble underdispersion), so the edge shrinks.

### Monthly Walk-Forward

Walk-forward with expanding training window, testing on each subsequent month:
- **18 of 21 months are positive** in out-of-sample testing
- 3 negative months: Jul 2024 (-$5.06), Aug 2024 (-$14.11), Oct 2024 (-$13.98)
- All 3 negative months are in the earliest period with tiny sample sizes (7-13 trades)
- Hit rate is stable: ranges from 71.4% to 97.0% across test months
- No systematic deterioration over time

**Concerning**: Nov-Dec 2025 shows outsized profits ($1,461 and $1,314) that are 3-4x the average month. This suggests either (a) a favorable regime or (b) the Kelly sizing ratcheted up as equity grew, amplifying returns from the same edge.

---

## 6. Position API Bug

**Location**: `src/uwam/daemon/cycle.py`, line 279

**Current code**: `qty = p.get("position", 0)`

**Status**: WORKS NOW, but fragile. The Kalshi V2 API currently returns both:
- `position` (legacy integer field, positive = YES net, negative = NO net)
- `position_fp` (fixed-point string, e.g., "-44.00")

After the March 12, 2026 fixed-point migration deadline, the legacy `position` field may be removed. At that point, `p.get("position", 0)` would silently return 0, causing the daemon to miss existing positions and potentially double-buy contracts.

**Recommended fix**:
```python
qty = int(float(p.get("position_fp", p.get("position", "0"))))
```

**Severity**: MEDIUM -- not currently broken but a ticking time bomb.

---

## 7. Execution Cost Sensitivity

| Slippage | Total PnL    | Notes                                |
|----------|-------------|--------------------------------------|
| 0.0c     | +$7,630.93  | Optimistic (midpoint fill)           |
| 0.5c     | +$6,658.45  | **Base case** (ask-side)             |
| 1.0c     | +$5,780.39  |                                      |
| 1.5c     | +$4,855.64  | Strict (ask + 1c)                    |
| 2.0c     | +$3,818.29  |                                      |
| 2.5c     | +$2,887.39  | Conservative (ask + 2c)              |
| 3.0c     | +$2,257.51  |                                      |
| 4.0c     | +$1,108.70  |                                      |
| 5.0c     | +$483.24    |                                      |
| **6.6c** | **$0**      | **Breakeven**                        |

**Verdict**: The strategy breaks even at 6.6c of slippage. Given that Kalshi NO-side spreads on these contracts are typically 1-3c, there is a meaningful cushion. However, the strategy's PnL drops nearly linearly with slippage -- each cent of slippage costs roughly $1,000 over the 1,096-trade backtest.

**Risk**: If the daemon's market impact widens spreads by 2-3c (plausible for illiquid contracts), the real operating slippage could be 3-5c, leaving only $500-$2,200 of PnL -- a much thinner margin.

---

## 8. Ensemble Underdispersion Quantification

| City           | N Days | Ens Std (F) | Error Std (F) | Dispersion Ratio | Status    |
|----------------|--------|-------------|---------------|-----------------|-----------|
| Minneapolis    | 25     | 1.66        | 1.79          | 0.925           | OK        |
| Seattle        | 55     | 1.28        | 1.74          | 0.735           | MILD      |
| Austin         | 604    | 1.78        | 2.47          | 0.721           | MILD      |
| Chicago        | 575    | 1.70        | 2.56          | 0.662           | MILD      |
| Miami          | 641    | 1.12        | 1.77          | 0.630           | MILD      |
| Denver         | 364    | 1.69        | 2.68          | 0.629           | MILD      |
| Dallas         | 25     | 1.41        | 2.28          | 0.617           | MILD      |
| Houston        | 63     | 1.28        | 2.16          | 0.593           | MILD      |
| Atlanta        | 31     | 1.60        | 2.86          | 0.560           | MILD      |
| Philadelphia   | 384    | 1.50        | 2.84          | 0.529           | MILD      |
| NYC            | 630    | 1.58        | 3.24          | 0.488           | MODERATE  |
| Las Vegas      | 51     | 0.91        | 1.93          | 0.474           | MODERATE  |
| Los Angeles    | 361    | 1.06        | 2.29          | 0.465           | MODERATE  |
| Phoenix        | 34     | 0.92        | 2.11          | 0.434           | MODERATE  |
| Washington     | 39     | 1.55        | 4.45          | 0.348           | MODERATE  |
| Boston         | 29     | 1.06        | 3.18          | 0.334           | MODERATE  |
| **San Francisco** | 48  | 0.94        | 3.22          | **0.291**       | **SEVERE**|

**Mean dispersion ratio**: 0.555 (ensemble is 55.5% of true spread)

**Interpretation**: The ECMWF ensemble is systematically underdispersed everywhere except Minneapolis (ratio 0.93). This confirms the physical basis of the strategy: the ensemble claims 1-2F spread, but reality is 2-4F, making bracket concentration a misleading signal that the market prices off of.

**Notable**: San Francisco has the worst underdispersion (0.291) and ALSO has negative PnL (-$75). Washington has extreme error std (4.45F) but too few ensemble days to exploit. This paradox suggests that underdispersion alone is necessary but not sufficient -- the market must also be pricing off ensemble-derived expectations for the edge to exist.

---

## 9. Concentration Risk

### PnL Concentration

| City           | PnL          | % of Total |
|----------------|-------------|------------|
| Miami          | +$2,156.54  | 32.4%      |
| Philadelphia   | +$1,356.05  | 20.4%      |
| Austin         | +$1,331.68  | 20.0%      |
| **Top 3 Total** | **+$4,844.27** | **72.8%** |

**This is a concerning level of concentration.** Nearly three-quarters of all PnL comes from 3 cities.

### Tail Risk

- **Maximum single-day loss**: -$300.68 (January 26, 2026)
- **Maximum drawdown**: -$747.58 (106% of $708 bankroll!)
- The drawdown exceeding the bankroll is possible because the bankroll grows with cumulative PnL; the drawdown peak-to-trough happened after a significant run-up.

### Robustness Check

- **Without Miami**: PnL = +$4,501.90, hit rate = 89.7% -- still clearly profitable
- **Without top 3 cities**: PnL = +$1,814.18 (estimated) -- still positive but with much less conviction

---

## 10. Fee Drag Analysis

### Overall

| Metric                          | Value       |
|---------------------------------|-------------|
| Total fees paid                 | $1,076.37   |
| Gross profit (winning trades)   | $15,319.47  |
| Fee drag (fees / gross profit)  | 7.0%        |

### By YES Price Bucket

| Price Bucket | N Trades | Avg Fee  | Avg PnL   | Fee as % of |PnL| |
|-------------|----------|----------|-----------|---------------------|
| 3-10c       | 334      | $0.380   | +$2.57    | 5.5%                |
| 10-15c      | 235      | $0.730   | +$4.66    | 4.8%                |
| 15-20c      | 188      | $1.053   | +$10.39   | 5.1%                |
| 20-25c      | 147      | $1.498   | +$6.74    | 4.1%                |
| 25-30c      | 158      | $1.860   | +$8.69    | 4.0%                |

**Fee drag is modest and relatively uniform** across price buckets (4-6%). The Kalshi fee formula (7% * n * P * (1-P)) is maximized at P=50c and drops for extreme prices, which helps the strategy since it targets YES < 30c.

**Fee-edge crossover**: At YES = 4c, the edge turns negative after fees. This is the very bottom of the tradeable range and the backtest already requires YES >= 3c. The practical implication is minor.

---

## Overall Verdict

### Strengths
1. **Real physical edge**: Ensemble underdispersion (ratio 0.56) is a well-documented meteorological phenomenon, not a data artifact
2. **Temporal robustness**: 18/21 OOS months positive, all 5 walk-forward folds positive
3. **frac_in adds value beyond price**: Incremental hit rate improvement of 1-7% across price buckets
4. **Generous slippage cushion**: 6.6c to breakeven vs typical 1-3c spreads
5. **Fees are manageable**: 7% of gross profit

### Weaknesses
1. **Concentration risk**: 72.8% of PnL from 3 cities. Miami alone is 32%.
2. **Small information coefficient**: rho = 0.065. frac_in is a weak signal that works through high sample rates.
3. **City heterogeneity**: Only 6/17 cities are individually significant. 4 cities lose money.
4. **Summer weakness**: EV/trade drops to $2.94 in summer (vs $7.61 in spring)
5. **Drawdown risk**: $748 max drawdown vs $708 starting bankroll is uncomfortable
6. **In-sample filter selection**: The 0.50/30c thresholds were chosen after seeing the data. The OOS validation mitigates but doesn't eliminate this concern.

### Bugs to Fix
1. **Position API**: `p.get("position", 0)` should use `position_fp` -- will break after Kalshi fixed-point migration
2. **DST settlement window**: `tmax_extractor.py` uses clock midnight instead of LST midnight -- low impact but technically wrong

### Recommendations
1. Consider excluding Boston, Dallas, Phoenix from live trading (all have < 80% hit rate and negative PnL)
2. Add city-level notional caps to prevent concentration from growing further
3. Fix the position API to use `position_fp` before the fixed-point migration goes live
4. Monitor summer performance separately -- the edge may be too thin to trade in June-August
5. Consider reducing Kelly fraction during drawdowns (the max drawdown exceeds starting capital)
6. Fix the DST bug in `tmax_extractor.py` even though impact is low -- it's a correctness issue

---

*Analysis run on 2026-03-21. Raw data saved to `data/daemon/deep_audit_results.json`. Audit script at `scripts/_deep_audit.py`.*
