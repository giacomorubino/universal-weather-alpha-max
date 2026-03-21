# V1 Live Strategy Specification — frac_in V3

## Strategy Identity

- **Name**: frac_in_v3
- **Version**: 1.0.0
- **Score**: frac_in (fraction of ensemble members inside contract bracket)
- **Side**: NO only
- **Contracts**: Brackets (B) only — tails excluded in V1

## Economic Mechanism

The frac_in score exploits **ensemble underdispersion mispricing**:

1. ECMWF IFS025 ensemble members cluster inside certain brackets
2. Higher frac_in → ensemble says bracket outcome is more likely
3. Market tends to **overprice** these brackets (underdispersion effect)
4. Buying NO on high-frac_in brackets captures systematic mispricing
5. This is a **cross-sectional ranking signal**, not a probability model

**Key insight**: frac_in has NEGATIVE IC with YES settlement (-0.062) but
POSITIVE IC with NO return (+0.039). The signal is counter-intuitive but
empirically validated.

## Evidence Base

### Replay Results (UWAM, fixed $25/trade, B-only)

| Configuration | Trades | Sharpe | Hit Rate | PnL |
|---------------|--------|--------|----------|-----|
| V1 whitelist (13 cities) | 6,789 | 2.10 | 76.6% | $3,184 |
| All cities | 6,971 | 2.79 | 77.6% | $4,605 |
| Random NO baseline | 6,971 | 1.19 | 75.8% | $2,075 |

### City Whitelist (Replay Evidence)

Included (positive PnL in replay):
- NYC, Denver, Chicago, Austin, Washington, Houston
- San Francisco, Philadelphia, Phoenix, Las Vegas
- Dallas, Boston, Minneapolis

Excluded (negative PnL):
- Seattle (-$670), Miami (-$2,266), Los Angeles (-$119), Atlanta (-$227)

### Price Bucket Analysis

| Bucket | Trades | PnL | Hit Rate |
|--------|--------|-----|----------|
| <15¢ YES | 1,563 | +$885 | 93.7% |
| 15-30¢ YES | 2,425 | +$1,748 | 81.4% |
| 30-50¢ YES | 2,533 | -$212 | 64.1% |
| 50-70¢ YES | 265 | +$747 | 52.5% |

**Key finding**: Cheap NO contracts (<30¢ YES = >70¢ NO) are the most
reliable bucket. The 30-50¢ range is marginally negative. V1 uses the
default [3¢, 90¢] YES price filter.

## What Was Intentionally Excluded

| Component | Why Excluded |
|-----------|-------------|
| Tail contracts (T) | No validated geometry signal; sign unclear |
| kde_edge scoring | Anti-predictive on real ensemble (Sharpe -0.61) |
| Lambda/reliability | Collapsed to ~0 on real data |
| Pseudo-ensemble | Ex-post calibrated, inflates backtest |
| Composite/Ridge | Not validated for live; V1 is zero-parameter |
| Compounding sizing | Validate signal first |
| Passive execution | Unnecessary complexity for V1 |

## Honest Limitations

1. **Sharpe difference**: UWAM replay (2.1) vs predmarket original (~3.96).
   Difference due to: different sizing (fixed vs Kelly), different contract
   universe (B-only vs B+T), city whitelist. The directional relationship
   (frac_in >> random >> kde_edge) is preserved.

2. **No price-bucket filtering**: V1 trades all price buckets. The 30-50¢
   range is marginally negative but contributes diversification.

3. **Tail exclusion**: Tails had 84% hit rate in the canonical backtest but
   this was with a different scoring method. No geometry-specific tail signal
   has been validated.

4. **Weekend/holiday gaps**: No special handling for weekends. Ensemble
   forecasts degrade beyond D+2. V1 is next-day only.
