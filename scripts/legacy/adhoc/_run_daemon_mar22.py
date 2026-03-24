#!/usr/bin/env python3
"""One-shot daemon signal scan for Mar 22 — uses production cycle.py with correct thresholds.

Uses the DAEMON pipeline (not run_shadow.py):
  - frac_in >= 0.55 (walk-forward validated)
  - Fixed $50/trade sizing
  - Boston/Phoenix excluded (walk-forward)
  - YES < 30c only
  - B-only, bid_ask quoted only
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

state = DaemonState()
summary = run_signal_cycle(
    state=state,
    bankroll=BANKROLL,
    target_date=TARGET,
    window_name="manual_scan",
    root=ROOT,
    dry_run=True,
)

print()
print("=" * 70)
print("  DAEMON SIGNAL SUMMARY — Mar 22 (production thresholds)")
print("=" * 70)
print(f"  Discovered (B, YES<30c, excl Boston/Phoenix): {summary.n_discovered}")
print(f"  Scored:                {summary.n_scored}")
print(f"  Pass frac_in >= 0.55: {summary.n_after_frac_filter}")
print(f"  After dedup:          {summary.n_after_dedup}")
print(f"  Orders attempted:     {summary.n_orders_attempted}")
print(f"  Dry run fills:        {summary.n_filled}")
print(f"  Total notional:       ${summary.total_notional:.2f}")
if summary.city_notionals:
    print(f"  City breakdown:")
    for city, notl in sorted(summary.city_notionals.items(), key=lambda x: -x[1]):
        print(f"    {city:<20s} ${notl:.2f}")
if summary.skipped_cities:
    print(f"  Skipped (no ensemble): {', '.join(summary.skipped_cities)}")
if summary.errors:
    print(f"  Errors: {summary.errors}")
print("=" * 70)
