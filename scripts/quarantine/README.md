# QUARANTINED SCRIPTS

These scripts are quarantined because they violate remediation principles.
They are preserved for reference but MUST NOT be used for live trading.

## Why quarantined:

### execute_*.py (4 scripts)
- Hardcoded dates and bankrolls
- Bypass canonical runner (run_shadow.py)
- Manual overrides (Phoenix top-up)
- Cause version drift (4 strategy versions in 3 days)
- **Replacement**: Use `scripts/run_shadow.py --live` exclusively

### city_filter.py
- Selects city blacklist from FULL-SAMPLE PnL (data mining)
- No temporal split or walk-forward logic
- **Replacement**: No city blacklist in remediated config

### strategy_optimization.py
- Cascading parameter sweep (2000+ configs) without multiple-testing correction
- City blacklist baked in before optimization
- OOS analysis uses different params than production
- **Replacement**: Fixed ex-ante parameters in RemediatedConfig
