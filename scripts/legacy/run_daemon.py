#!/usr/bin/env python3
"""Weather alpha daemon — automated frac_in V3 trading on Kalshi.

Runs continuously in a WSL terminal. Trades high-conviction frac_in signals
during optimal ECMWF forecast windows.

Strategy (backtest-validated):
  Signal:  frac_in >= 0.50 AND YES < 30c → 92% NO hit rate, $1.54 EV/trade
  Side:    NO-only, B contracts only, all 20 cities
  Sizing:  Kelly-by-tier (3-6% equity), quarter-Kelly, $150 cap
  Windows: 5:50-6:30 PM ET (12z ECMWF) and 4:30-5:30 AM ET (00z ECMWF)

Architecture: Simple while-True loop with intelligent scheduling.
  - Not async, no APScheduler dependency
  - Scans every 10 minutes within a trading window
  - Sleeps between windows
  - Handles all errors with exponential backoff, never crashes
  - State persists to JSON, survives restarts

Usage (WSL):
    # Dry run (full pipeline, no orders placed):
    python scripts/run_daemon.py --bankroll 708

    # Live trading:
    python scripts/run_daemon.py --bankroll 708 --live

    # Kill daemon remotely:
    python scripts/run_daemon.py --bankroll 0 --kill

    # Reset state:
    python scripts/run_daemon.py --bankroll 0 --reset

    # Background with nohup:
    nohup python scripts/run_daemon.py --bankroll 708 --live 2>&1 | tee data/daemon/daemon.log &

    # Or in tmux/screen for interactive monitoring.
"""
from __future__ import annotations

import argparse
import json
import logging
import signal
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uwam.daemon.scheduler import (
    get_active_window, seconds_until_next_window, next_window_description, ET,
)
from uwam.daemon.state import DaemonState
from uwam.daemon.cycle import run_signal_cycle

# ── Logging setup ──
# Rotating file handler would be nice but stdlib RotatingFileHandler is fine.
# For now: stderr + optional file via tee/nohup.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-5s %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("daemon")

# ── Paths ──
ROOT = Path(__file__).resolve().parents[1]
STATE_PATH = ROOT / "data" / "daemon" / "daemon_state.json"
TRADE_LOG = ROOT / "data" / "daemon" / "trades.jsonl"
ERROR_LOG = ROOT / "data" / "daemon" / "errors.jsonl"

# ── Constants ──
SCAN_INTERVAL_S = 300       # 5 minutes between cycles within a window
DAILY_LOSS_LIMIT = 100.0    # Stop trading after $100 daily loss
MAX_BACKOFF_S = 300          # 5 minutes max error backoff
HOURLY_WAKEUP_S = 3600      # Wake every hour outside windows to re-check


class DaemonRunner:
    """Main daemon loop — schedule, execute, persist."""

    def __init__(self, bankroll: float, dry_run: bool = True):
        self.bankroll = bankroll
        self.dry_run = dry_run
        self.state = DaemonState.load(STATE_PATH)
        self._shutdown = False

        # Graceful shutdown on SIGINT/SIGTERM
        signal.signal(signal.SIGINT, self._handle_signal)
        signal.signal(signal.SIGTERM, self._handle_signal)

    def _handle_signal(self, signum, frame):
        logger.info("Signal %d received - finishing current work, then shutting down...", signum)
        self._shutdown = True

    def run(self) -> None:
        """Main loop. Runs until killed or shutdown signal."""
        mode_str = "DRY RUN" if self.dry_run else "LIVE"

        print("=" * 60)
        print(f"  UWAM Weather Alpha Daemon v1.0")
        print(f"  Mode:     {mode_str}")
        print(f"  Bankroll: ${self.bankroll:.2f}")
        print(f"  State:    {STATE_PATH}")
        print(f"  Logs:     {TRADE_LOG.parent}")
        print(f"  Strategy: frac_in >= 0.50, YES < 30c, NO-only, B-only")
        print(f"  Windows:  4:30-5:30 AM ET (00z) | 5:50-6:30 PM ET (12z)")
        print("=" * 60)
        print()

        while not self._shutdown:
            try:
                self._tick()
            except KeyboardInterrupt:
                logger.info("KeyboardInterrupt - shutting down")
                break
            except Exception as e:
                self.state.consecutive_errors += 1
                self._log_error(str(e))
                logger.error("Unhandled error (#%d): %s",
                             self.state.consecutive_errors, e, exc_info=True)

                if self.state.consecutive_errors > 10:
                    backoff = MAX_BACKOFF_S
                    logger.error("10+ consecutive errors! Backing off %ds", backoff)
                    self._write_alert(f"10+ consecutive errors. Last: {e}")
                else:
                    backoff = min(30 * (2 ** (self.state.consecutive_errors - 1)),
                                  MAX_BACKOFF_S)

                self._interruptible_sleep(backoff)
                self.state.save(STATE_PATH)

        # Graceful exit
        self.state.save(STATE_PATH)
        logger.info("Daemon stopped. State saved.")

    def _tick(self) -> None:
        """One iteration of the main loop."""
        now_et = datetime.now(ET)

        # ── Daily reset at midnight ET ──
        today_str = now_et.date().isoformat()
        if self.state.current_date != today_str:
            logger.info("=== New trading day: %s (was %s) ===",
                        today_str, self.state.current_date or "none")
            self.state.reset_daily(now_et.date())
            self.state.save(STATE_PATH)

        # ── Kill switch ──
        if self.state.killed:
            logger.warning("Kill switch active: %s", self.state.kill_reason)
            self._shutdown = True
            return

        # ── Daily loss limit ──
        if self.state.daily_pnl < -DAILY_LOSS_LIMIT:
            logger.warning("Daily loss limit hit ($%.2f). Sleeping until tomorrow.",
                           self.state.daily_pnl)
            self._sleep_until_tomorrow(now_et)
            return

        # ── Check trading window ──
        window = get_active_window(now_et)
        if window is None:
            wait_s = seconds_until_next_window(now_et)
            desc = next_window_description(now_et)
            wait_capped = min(wait_s, HOURLY_WAKEUP_S)
            logger.info("Outside trading window. Next: %s (in %.0f min). Sleeping %.0f min.",
                        desc, wait_s / 60, wait_capped / 60)
            self._interruptible_sleep(wait_capped)
            return

        # ── Cycle spacing (10 min minimum) ──
        last = self.state.last_cycle_time
        if last is not None:
            elapsed = (datetime.now(ZoneInfo("UTC")) - last).total_seconds()
            if elapsed < SCAN_INTERVAL_S:
                remaining = SCAN_INTERVAL_S - elapsed
                logger.info("Cycle spacing: %.0fs until next scan", remaining)
                self._interruptible_sleep(remaining)
                return

        # ── Determine target date ──
        target_date = now_et.date() + timedelta(days=window.target_offset_days)

        # ── Run signal cycle ──
        cycle_num = self.state.total_cycles_today + 1
        logger.info("=" * 50)
        logger.info("CYCLE #%d | Window: %s | Target: %s | %s",
                    cycle_num, window.name, target_date,
                    now_et.strftime("%I:%M %p ET"))

        summary = run_signal_cycle(
            state=self.state,
            bankroll=self.bankroll,
            target_date=target_date,
            window_name=window.name,
            root=ROOT,
            dry_run=self.dry_run,
        )

        # ── Update state ──
        self.state.record_cycle(
            n_filled=summary.n_filled,
            notional=summary.total_notional,
            city_notionals=summary.city_notionals,
            new_tickers=summary.new_tickers,
        )
        self.state.save(STATE_PATH)

        # ── Log results ──
        self._log_cycle(summary)

        logger.info("CYCLE DONE | Discovered=%d | Scored=%d | Qualified=%d | "
                    "Filled=%d | Notional=$%.2f",
                    summary.n_discovered, summary.n_scored,
                    summary.n_after_frac_filter, summary.n_filled,
                    summary.total_notional)
        if summary.balance_before is not None:
            b_after = summary.balance_after if summary.balance_after is not None else 0
            logger.info("Balance: $%.2f -> $%.2f", summary.balance_before, b_after)
        if summary.errors:
            logger.warning("Cycle errors: %s", "; ".join(summary.errors))
        if summary.skipped_cities:
            logger.info("Skipped cities (no ensemble): %s",
                        ", ".join(summary.skipped_cities))

        # ── Wait for next scan ──
        self._interruptible_sleep(SCAN_INTERVAL_S)

    # ── Helpers ──

    def _interruptible_sleep(self, seconds: float) -> None:
        """Sleep that can be interrupted by shutdown signal."""
        end = time.time() + seconds
        while time.time() < end and not self._shutdown:
            time.sleep(min(1.0, end - time.time()))

    def _sleep_until_tomorrow(self, now_et: datetime) -> None:
        """Sleep until just after midnight ET."""
        tomorrow = now_et.date() + timedelta(days=1)
        midnight = datetime.combine(tomorrow, datetime.min.time().replace(minute=1),
                                    tzinfo=ET)
        wait_s = (midnight - now_et).total_seconds()
        self._interruptible_sleep(max(0.0, wait_s))

    def _log_cycle(self, summary) -> None:
        """Append cycle summary to trades JSONL."""
        TRADE_LOG.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "ts": datetime.now(ZoneInfo("UTC")).isoformat(),
            "cycle_id": summary.cycle_id,
            "target_date": summary.target_date,
            "window": summary.window_name,
            "dry_run": self.dry_run,
            "n_discovered": summary.n_discovered,
            "n_scored": summary.n_scored,
            "n_qualified": summary.n_after_frac_filter,
            "n_deduped": summary.n_after_dedup,
            "n_attempted": summary.n_orders_attempted,
            "n_filled": summary.n_filled,
            "n_failed": summary.n_failed,
            "notional": round(summary.total_notional, 2),
            "tickers": summary.new_tickers,
            "city_notionals": {k: round(v, 2) for k, v in summary.city_notionals.items()},
            "balance_before": summary.balance_before,
            "balance_after": summary.balance_after,
            "errors": summary.errors,
        }
        with open(TRADE_LOG, "a") as f:
            f.write(json.dumps(record, default=str) + "\n")

    def _log_error(self, error: str) -> None:
        """Append error to error JSONL."""
        ERROR_LOG.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "ts": datetime.now(ZoneInfo("UTC")).isoformat(),
            "error": error,
            "consecutive": self.state.consecutive_errors,
        }
        with open(ERROR_LOG, "a") as f:
            f.write(json.dumps(record, default=str) + "\n")

    def _write_alert(self, message: str) -> None:
        """Write an alert file for external monitoring."""
        alert_path = ROOT / "data" / "daemon" / "ALERT.txt"
        alert_path.parent.mkdir(parents=True, exist_ok=True)
        alert_path.write_text(
            f"DAEMON ALERT - {datetime.now(ET).isoformat()}\n"
            f"{message}\n"
            f"Consecutive errors: {self.state.consecutive_errors}\n"
        )


def main():
    parser = argparse.ArgumentParser(
        description="UWAM Weather Alpha Daemon - automated frac_in trading",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  python scripts/run_daemon.py --bankroll 708              # dry run
  python scripts/run_daemon.py --bankroll 708 --live       # real orders
  python scripts/run_daemon.py --bankroll 0 --kill         # stop daemon
  python scripts/run_daemon.py --bankroll 0 --reset        # fresh state
""",
    )
    parser.add_argument("--bankroll", type=float, required=True,
                        help="Current account equity in dollars")
    parser.add_argument("--live", action="store_true",
                        help="Place REAL orders (default: dry run)")
    parser.add_argument("--kill", action="store_true",
                        help="Set kill switch - daemon stops on next check")
    parser.add_argument("--reset", action="store_true",
                        help="Reset daemon state (clears daily counters, held tickers)")
    parser.add_argument("--status", action="store_true",
                        help="Print current daemon state and exit")
    args = parser.parse_args()

    # ── Kill switch ──
    if args.kill:
        state = DaemonState.load(STATE_PATH)
        state.killed = True
        state.kill_reason = f"manual_kill at {datetime.now(ET).strftime('%Y-%m-%d %H:%M ET')}"
        state.save(STATE_PATH)
        print(f"Kill switch SET. Daemon will stop on next cycle check.")
        print(f"To restart: python scripts/run_daemon.py --bankroll <N> --reset")
        return

    # ── Reset ──
    if args.reset:
        state = DaemonState()
        state.save(STATE_PATH)
        print(f"State reset. Fresh start on next run.")
        return

    # ── Status ──
    if args.status:
        state = DaemonState.load(STATE_PATH)
        print(f"Date:         {state.current_date}")
        print(f"Last cycle:   {state.last_cycle_utc}")
        print(f"Cycles today: {state.total_cycles_today}")
        print(f"Daily PnL:    ${state.daily_pnl:.2f}")
        print(f"Daily notl:   ${state.daily_notional:.2f}")
        print(f"Held:         {len(state.held_tickers)} tickers")
        print(f"Errors:       {state.consecutive_errors} consecutive")
        print(f"Killed:       {state.killed} ({state.kill_reason})")
        if state.held_tickers:
            print(f"Tickers:      {', '.join(state.held_tickers[:10])}")
            if len(state.held_tickers) > 10:
                print(f"              ... and {len(state.held_tickers) - 10} more")
        return

    # ── Validate ──
    if args.bankroll <= 0:
        parser.error("--bankroll must be positive for daemon mode")

    if args.live:
        print()
        print("  *** WARNING: LIVE MODE - REAL ORDERS WILL BE PLACED ***")
        print(f"  Bankroll: ${args.bankroll:.2f}")
        print(f"  Max per trade: $150")
        print(f"  Daily notional cap: $500")
        print()
        confirm = input("  Type 'CONFIRM' to proceed: ")
        if confirm.strip() != "CONFIRM":
            print("  Aborted.")
            return

    # ── Run ──
    runner = DaemonRunner(bankroll=args.bankroll, dry_run=not args.live)
    runner.run()


if __name__ == "__main__":
    main()
