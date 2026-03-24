#!/usr/bin/env python3
"""Execute Austin signal for Mar 22 — LIVE ORDER.

Signal: KXHIGHAUS-26MAR22-B90.5 | frac_in=0.640 | YES=$0.25 | NO=$0.75
Sizing: Fixed $50 notional → 67 contracts
Pipeline: daemon cycle.py with production thresholds
"""
import sys
from pathlib import Path
from datetime import date

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uwam.daemon.state import DaemonState
from uwam.daemon.cycle import run_signal_cycle

ROOT = Path(__file__).resolve().parents[1]
TARGET = date(2026, 3, 22)
BANKROLL = 862.0

print("*** LIVE EXECUTION — Austin Mar 22 ***")
print("Pipeline: daemon cycle.py (frac_in >= 0.55, $50/trade, Boston/Phoenix excluded)")
print()

state = DaemonState()
summary = run_signal_cycle(
    state=state,
    bankroll=BANKROLL,
    target_date=TARGET,
    window_name="manual_exec",
    root=ROOT,
    dry_run=False,  # LIVE
)

print()
print("=" * 70)
print("  EXECUTION RESULT")
print("=" * 70)
print(f"  Orders attempted: {summary.n_orders_attempted}")
print(f"  Filled:           {summary.n_filled}")
print(f"  Failed:           {summary.n_failed}")
print(f"  Total notional:   ${summary.total_notional:.2f}")
print(f"  Balance before:   ${summary.balance_before:.2f}" if summary.balance_before else "  Balance before:   N/A")
print(f"  Balance after:    ${summary.balance_after:.2f}" if summary.balance_after else "  Balance after:    N/A")
if summary.new_tickers:
    print(f"  Filled tickers:   {', '.join(summary.new_tickers)}")
if summary.errors:
    print(f"  Errors:           {summary.errors}")
print("=" * 70)
