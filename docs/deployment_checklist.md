# Deployment Checklist

## Before Shadow

- [x] Verification suite passing (17/17 tests)
- [x] Sign audit complete (frac_in positive IC confirmed)
- [x] Strategy config frozen
- [x] Station registry verified
- [x] Tmax interpolation tested
- [x] Geometry features tested
- [ ] Kalshi API client wired and tested
- [ ] Market discovery connected to live data
- [ ] Live ensemble fetch tested against historical parity
- [ ] Shadow logging infrastructure validated
- [ ] Daily settlement reconciliation tested

## Before Micro-Live

- [ ] 14+ days of shadow data collected
- [ ] Shadow fill rate > 80%
- [ ] Shadow net edge positive after costs
- [ ] No parity drift detected (live vs historical features)
- [ ] City-level performance consistent with replay
- [ ] Kill switch tested
- [ ] Risk limits tested
- [ ] Order placement tested (dry run)

## Before Scale

- [ ] 50+ live settled observations
- [ ] Live Sharpe > 0.5
- [ ] Max drawdown < 20%
- [ ] No city-level catastrophic underperformance
- [ ] Score distribution stable vs historical
- [ ] Fill quality within expectations

## Promotion Thresholds

| Metric | Shadow → Micro | Micro → Scale |
|--------|---------------|---------------|
| Min observations | 100 settled | 200 settled |
| Min net edge/trade | > $0.00 | > $0.10 |
| Max drawdown | < 15% | < 20% |
| Min hit rate | > 65% | > 70% |
| Score-outcome IC | > 0 | > 0.05 |
| Parity drift | < 5% feature deviation | < 3% |
