# UWAM — Universal Weather Alpha Max

## Strategy V2 (March 2026)

Simplified market mispricing strategy for Kalshi daily high-temperature bracket contracts.

**Core insight**: Kalshi systematically overprices YES on B-bracket contracts in the 5-25c range by 2-3 percentage points. Selling NO on these contracts generates consistent positive edge without requiring any ensemble forecast model.

### How to Run

```bash
# Backtest (comprehensive, all analytics)
wsl bash -c "cd /mnt/c/Users/giaco/projects/universal-weather-alpha-max && source /mnt/c/Users/giaco/projects/predmarket/.wsl_venv/bin/activate && python3 scripts/comprehensive_backtest.py"

# Collect NWS CLI data (settlement ground truth)
wsl bash -c "cd /mnt/c/Users/giaco/projects/universal-weather-alpha-max && source /mnt/c/Users/giaco/projects/predmarket/.wsl_venv/bin/activate && python3 scripts/collect_nws_cli.py"
```

### Strategy Rules
1. Universe: B-type bracket contracts only
2. Price filter: YES between 5c and 25c
3. Side: ALWAYS buy NO
4. Sizing: Fixed $50 notional per trade
5. Entry: Post NO at ask-1c (passive, 0c effective slippage)
6. Walk-forward city exclusion: exclude cities with negative historical PnL

### Key Results (definitive backtest, 100% real data)
- **Sharpe: 3.43** (0c slippage, best range 5-25c)
- **Hit rate: 88.0%** | EV/trade: $0.98
- **Bootstrap 95% CI**: Sharpe [2.06, 5.09], P(profitable) = 100%
- **Walk-forward OOS**: Sharpe 1.88, 13/18 positive months
- **Walk-forward + city exclusion**: OOS Sharpe 4.37

### Data Sources
- **Settlement**: NWS CLI from IEM (`mesonet.agron.iastate.edu/json/cli.py`) — 100% match with Kalshi
- **Markets**: Kalshi settled contracts + D-1 7pm snapshot prices (from predmarket project)
- **NO pseudo-ensemble, NO simulation** — all backtests use real historical data

### Settlement Rule (CRITICAL)
- Bracket `[lo, hi]` is a **closed interval** — NWS high == hi DOES settle YES
- B55.5 covers {55, 56}: `nws_high == floor(midpoint) OR nws_high == ceil(midpoint)`
- NWS uses round-half-up: `math.floor(value + 0.5)`

### Key Files
- `scripts/comprehensive_backtest.py` — Full backtest with Monte Carlo, seasonal, slippage sweep
- `scripts/collect_nws_cli.py` — NWS CLI data collector
- `scripts/definitive_backtest.py` — Earlier version of backtest
- `data/nws_cli/` — NWS settlement data (14,414 obs-days, 20 cities)
- `data/comprehensive_backtest/` — Backtest results

### Dependencies
- Uses predmarket project's `.wsl_venv` and market data parquets
- Market data: `predmarket/data/weather/kalshi_markets/settled_markets_metadata.parquet`
- Snapshot prices: `predmarket/data/weather/kalshi_markets/snapshot_prices_progress.parquet`

### Rules
- Always use WSL for running Python scripts
- Never use pseudo-ensemble data for backtesting (use NWS CLI ground truth)
- All walk-forward analysis must be non-circular (train on past only)
