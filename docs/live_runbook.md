# V1 Live Deployment Runbook

## Pre-Deployment Checklist

- [ ] Replay parity confirmed (Sharpe >1.5, hit rate >70%)
- [ ] 14+ shadow days collected
- [ ] Shadow net PnL positive after estimated fees
- [ ] No city-level anomalies in shadow
- [ ] All tests passing (44+)
- [ ] WSL venv has all dependencies
- [ ] Kalshi trading key tested (place + cancel a $0.01 order)
- [ ] Kill switch tested manually

## Environment Setup

```bash
# WSL only — never run on Windows directly
cd /mnt/c/Users/giaco/projects/universal-weather-alpha-max

# Activate venv
source .wsl_venv/bin/activate

# Required env vars (from .env or predmarket/.env):
# KALSHI_READ_ONLY=<read-only API key ID>
# KALSHI_PRIVATE_KEY_PATH=<path to read-only .key file>
# KALSHI_TRADING_KEY=<trading API key ID>        (live mode only)
# KALSHI_TRADING_KEY_PATH=<path to trading .key file>  (live mode only)

# WSL key path override if needed:
export KALSHI_PRIVATE_KEY_PATH=/mnt/c/Users/giaco/OneDrive/Desktop/kalshi_read_only.key
```

## Daily Shadow Run

```bash
# Run shadow for tomorrow (default)
python scripts/run_shadow.py

# Run shadow for specific date
python scripts/run_shadow.py --target-date 2026-03-17

# Shadow with custom bankroll
python scripts/run_shadow.py --bankroll 969.54
```

## Micro-Live V1 Run

```bash
# LIVE MODE — places real orders on Kalshi
python scripts/run_shadow.py --live --bankroll 969.54

# LIVE with specific cities (override whitelist)
python scripts/run_shadow.py --live --bankroll 969.54 --cities NYC Denver Austin
```

## Reconciliation

```bash
# After settlement (next day ~midnight ET)
python scripts/run_reconciliation.py --date 2026-03-16
```

## V1 Strategy Spec

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Score | frac_in V3 | Sharpe 2.1-2.8 in replay |
| Side | NO only | Structural premium + underdispersion alpha |
| Contracts | B (brackets) only | No validated tail signal |
| Cities | 13-city whitelist | Replay-positive cities only |
| Sizing | Fixed $25/trade | Validate before compounding |
| Top-k | 10/day | Diversification |
| Daily cap | $250/day | 10 trades × $25 |
| City cap | $75/city/day | Max 3 trades per city |
| Execution | Aggressive NO at ask | Simple, reliable |
| Kill switch | 25% DD from peak | Emergency halt |
| Daily loss | $100 | Stop-loss per day |

## Safety Gates (Fail-Closed)

| Gate | Threshold | Action if Fails |
|------|-----------|-----------------|
| Quote freshness | >60 seconds | Cancel order |
| Two-sided book | Missing bid or ask | Cancel order |
| Crossed book | Bid >= ask | Cancel order |
| Spread | >10¢ | Cancel order |
| Price sanity | Outside [1¢, 99¢] | Cancel order |
| Balance | < cost + fee | Cancel order |
| Duplicate ticker | Already ordered | Cancel order |
| Ensemble members | <30 valid | Skip city |

## Kill Switch / Emergency Stop

**Automatic**: If cumulative drawdown exceeds 25% of peak equity, the system
sets `killed=True` and refuses all further orders until manually reset.

**Manual kill**:
1. Cancel all open orders on Kalshi (via website or API)
2. No code changes needed — just don't run the script

**Resume after kill**:
1. Investigate what happened
2. Run reconciliation to understand losses
3. If continuing: restart with updated bankroll

## Monitoring Dashboard Fields

Every run logs to `data/execution/cycle.jsonl`:
- `n_filled`, `n_rejected`, `n_cancelled`, `n_failed`
- `total_cost_cents`, `total_fees_dollars`
- `balance_before_cents`, `balance_after_cents`

Every order logs to `data/execution/orders.jsonl`:
- Full quote snapshot at decision time
- All safety check results
- Exchange response
- State transitions

## Promotion Thresholds

### Shadow → Micro-Live

| Metric | Threshold |
|--------|-----------|
| Min shadow observations | 100 settled contracts |
| Shadow hit rate | >65% |
| Shadow net edge after fees | >$0.00 per trade |
| Max shadow DD | <30% |
| Parity with replay | Sharpe within 50% of replay |
| No city catastrophe | No single city >$50 loss |

### Micro-Live → Scaled Live

| Metric | Threshold |
|--------|-----------|
| Min live observations | 200 settled contracts |
| Live Sharpe | >0.5 (annualized) |
| Live hit rate | >65% |
| Max drawdown | <25% |
| Score-outcome IC | >0 |
| No city catastrophe | No single city >3% of bankroll loss |

### Failure Conditions (Halt Deployment)

- Cumulative DD >25% → automatic kill switch
- Daily loss >$100 → stop for rest of day
- 3 consecutive losing days → manual review required
- Any data quality veto triggered 3+ times → investigate
- Live performance <50% of shadow performance → pause and investigate
