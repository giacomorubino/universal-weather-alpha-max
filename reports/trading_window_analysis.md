# Trading Window Analysis — UWAM V2

## Backtest Entry Timing

The comprehensive backtest uses **D-1 7pm ET snapshot prices** — the last trade price before 7:00 PM Eastern on the day before the event.

This means:
- **All backtest results assume PM-window entry** (trading tomorrow's contracts in the evening)
- The AM window (trading today's contracts in the morning) was NOT tested in the backtest
- The backtest edge numbers (Sharpe 3.43, 88% hit rate) apply specifically to PM-window timing

## Window Comparison

| Window | Time (ET) | Targets | Tested in Backtest? |
|--------|-----------|---------|---------------------|
| **PM (Primary)** | 5:00-7:00 PM | Tomorrow's contracts | YES (D-1 7pm snapshot) |
| **AM (Secondary)** | 4:30-8:00 AM | Today's contracts | NO |

## PM Window Advantages
1. **Backtest validated** — our Sharpe 3.43 was measured on PM-window prices
2. **Higher liquidity** — evening is peak trading time on Kalshi
3. **More contracts available** — D+1 contracts have wider selection
4. **Forecast information already in price** — by 7pm, the 12z ECMWF run has been available for ~5 hours, so market has already adjusted

## AM Window Hypothesis (NOT YET TESTED)
The user suspects AM trading may offer different pricing because:
- Overnight price changes (weather forecasts update at 00z, ~7pm ET)
- Morning traders may reprice based on fresh data
- Could create temporary mispricing as market adjusts

**This needs empirical testing.** To validate:
1. Collect AM snapshot prices (e.g., 8am ET) alongside PM snapshots
2. Compare edge (market P(YES) - true P(YES)) at AM vs PM
3. If AM has larger mispricing, the V2 strategy would benefit from AM entry

## AM Window Investigation (March 24, 2026)

Attempted to test AM window using `last_price` field from Kalshi market metadata as a proxy for event-day pricing. **Result: NOT POSSIBLE with existing data.**

- `last_price` is 0 for ALL 7,891 contracts in the tradeable range (YES 5-25c)
- `volume` is also 0 for all these contracts
- The metadata parquet only stores settlement outcomes and the D-1 7pm snapshot, not intraday prices

**To properly test the AM window, we need to:**
1. Start collecting AM snapshot prices (e.g., 7am-8am ET) alongside PM snapshots
2. Accumulate 3-6 months of AM data
3. Compare AM entry edge vs PM entry edge on the same contracts

This is a forward-looking data collection task, not something solvable with historical data.

## Current Recommendation

**Trade in the PM window (evening)** because:
- This is what the backtest validated (Sharpe 3.43 at D-1 7pm prices)
- No AM data exists to test the alternative
- Adding AM trading is a future research item requiring forward data collection

## Entry Mechanics

The V2 runner posts at **NO ask - 1c** (passive, 1c cheaper than live). This means:
- At 0c effective slippage: Sharpe 3.43 / $8,144 PnL
- If filled at posted price (-1c): Sharpe 5.40 / $14,593 PnL
- Actual slippage is between -1c and 0c depending on fill rate

Post passive and let the market come to you.
