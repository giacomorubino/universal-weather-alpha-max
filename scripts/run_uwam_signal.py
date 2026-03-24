#!/usr/bin/env python3
"""UWAM V2 — Production Signal Runner.

Usage:
  python run_uwam_signal.py              # Dry run (show signals, no orders)
  python run_uwam_signal.py --live       # Execute orders
  python run_uwam_signal.py --reconcile  # Reconcile settled positions with NWS CLI

Strategy V2: Market mispricing exploitation.
  - Universe: B-bracket contracts, YES 5-25c
  - Side: ALWAYS buy NO
  - Sizing: Fixed $50 notional
  - Entry: NO ask - 1c (passive)
  - Walk-forward city exclusion

NO ensemble model. NO frac_in. Pure market mispricing.
"""
import sys
import json
import uuid
import time
import math
import argparse
from pathlib import Path
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient
from uwam.data.market_discovery import discover_contracts
from uwam.risk.sizing import kalshi_fee

ROOT = Path(__file__).resolve().parents[1]
ET = ZoneInfo("America/New_York")
DATA_DIR = ROOT / "data" / "live_v2"
DATA_DIR.mkdir(parents=True, exist_ok=True)
NWS_DIR = ROOT / "data" / "nws_cli"

# ═══════════════════════════════════════════════════════
#  V2 STRATEGY CONSTANTS
# ═══════════════════════════════════════════════════════
MIN_YES_PRICE = 0.05      # 5c
MAX_YES_PRICE = 0.25      # 25c
FIXED_NOTIONAL = 50.0     # $50 per trade
MAX_DAILY_NOTIONAL = 500.0
MAX_CITY_NOTIONAL = 200.0
ENTRY_DISCOUNT_CENTS = 1   # post 1c below ask (passive)

# Walk-forward city exclusion (from comprehensive_backtest.py Section 4)
# These cities had negative PnL in the full backtest
CITY_EXCLUDE = {"Boston", "Washington DC", "Phoenix", "Houston", "Atlanta", "San Antonio"}


def kalshi_fee_calc(n, yes_price_cents):
    p = yes_price_cents / 100.0
    return math.ceil(0.07 * n * p * (1 - p) * 100) / 100.0


def load_trade_log():
    """Load existing trade log."""
    log_file = DATA_DIR / "trades.jsonl"
    trades = []
    if log_file.exists():
        with open(log_file) as f:
            for line in f:
                line = line.strip()
                if line:
                    trades.append(json.loads(line))
    return trades


def append_trade_log(record):
    """Append a trade to the log."""
    log_file = DATA_DIR / "trades.jsonl"
    with open(log_file, "a") as f:
        f.write(json.dumps(record, default=str) + "\n")


def run_signal(client, target_date, live=False):
    """Run one signal cycle for target_date."""
    now_et = datetime.now(ET)

    # 1. Balance check
    bal = client.get_balance()
    balance_cents = bal.get("balance", 0)
    balance = balance_cents / 100.0
    print("\n  Balance: ${:.2f}".format(balance))

    if balance < FIXED_NOTIONAL and live:
        print("  INSUFFICIENT BALANCE — need ${}".format(FIXED_NOTIONAL))
        return

    # 2. Get held positions for dedup
    resp = client.get_positions()
    held_set = set()
    held_details = []
    for p in resp.get("market_positions", []):
        ticker = p.get("ticker", "")
        qty = int(float(str(p.get("position_fp", p.get("position", "0")))))
        if qty != 0:
            held_set.add(ticker)
            held_details.append((ticker, qty))

    if held_details:
        print("\n  HELD POSITIONS: {}".format(len(held_details)))
        for t, q in held_details:
            print("    {} qty={}".format(t, q))

    # 3. Discover contracts
    contracts = discover_contracts(
        client, [target_date], cities=None,
        min_yes_price=MIN_YES_PRICE,
        max_yes_price=MAX_YES_PRICE,
    )
    contracts = [c for c in contracts if c.market_type == "B"]
    contracts = [c for c in contracts if c.city not in CITY_EXCLUDE]
    contracts = [c for c in contracts if c.price_source == "bid_ask"]
    contracts = [c for c in contracts if c.ticker not in held_set]

    print("\n  Discovered: {} qualifying contracts (B, YES {}-{}c, excl {}, deduped)".format(
        len(contracts), int(MIN_YES_PRICE*100), int(MAX_YES_PRICE*100),
        "/".join(sorted(CITY_EXCLUDE))))

    if not contracts:
        print("  No signals.")
        return

    # 4. Sort by YES price descending (highest mispricing first)
    contracts.sort(key=lambda c: c.yes_price, reverse=True)

    # 5. Size and display signals
    daily_notional = 0.0
    city_notional = {}
    signals = []

    print("\n  {:>3s} {:<36s} {:<14s} {:>5s} {:>5s} {:>4s} {:>8s} {:>8s}".format(
        "#", "Ticker", "City", "YES", "NO", "Qty", "Cost", "Action"))
    print("  " + "-" * 95)

    for i, c in enumerate(contracts):
        city = c.city
        yes_cents = int(round(c.yes_price * 100))
        no_ask_cents = 100 - yes_cents
        entry_cents = no_ask_cents - ENTRY_DISCOUNT_CENTS
        entry_price = entry_cents / 100.0

        n = int(FIXED_NOTIONAL / entry_price) if entry_price > 0.01 else 0
        if n <= 0:
            continue

        cost = n * entry_price
        fee = kalshi_fee_calc(n, yes_cents)

        # Risk checks
        action = "SIGNAL"
        if daily_notional + cost > MAX_DAILY_NOTIONAL:
            action = "SKIP (daily cap)"
        elif city_notional.get(city, 0) + cost > MAX_CITY_NOTIONAL:
            action = "SKIP (city cap)"
        elif not live:
            action = "DRY RUN"

        print("  {:>3d} {:<36s} {:<14s} {:>4d}c {:>4d}c {:>4d} ${:>7.2f} {}".format(
            i + 1, c.ticker, city, yes_cents, entry_cents, n, cost, action))

        if "SKIP" not in action:
            signals.append({
                "ticker": c.ticker,
                "city": city,
                "yes_price": c.yes_price,
                "no_ask_cents": no_ask_cents,
                "entry_cents": entry_cents,
                "n_contracts": n,
                "cost": cost,
                "fee": fee,
            })
            daily_notional += cost
            city_notional[city] = city_notional.get(city, 0) + cost

    print("\n  Total signals: {} | Daily notional: ${:.2f}".format(len(signals), daily_notional))

    # 6. Execute if live
    if live and signals:
        print("\n  EXECUTING {} orders...".format(len(signals)))
        for sig in signals:
            try:
                result = client.place_order(
                    ticker=sig["ticker"],
                    side="no",
                    action="buy",
                    count=sig["n_contracts"],
                    price=sig["entry_cents"],
                    type="limit",
                    client_order_id=str(uuid.uuid4()),
                )
                order = result.get("order", {})
                status = order.get("status", "?")
                fill = order.get("fill_count_fp", "0")
                remaining = order.get("remaining_count_fp", "0")

                print("    {} | Status={} Fill={} Remaining={}".format(
                    sig["ticker"], status, fill, remaining))

                # Log trade
                append_trade_log({
                    "ts": datetime.now(ET).isoformat(),
                    "target_date": str(target_date),
                    "ticker": sig["ticker"],
                    "city": sig["city"],
                    "side": "no",
                    "yes_price": sig["yes_price"],
                    "entry_cents": sig["entry_cents"],
                    "n_contracts": sig["n_contracts"],
                    "cost": sig["cost"],
                    "fee": sig["fee"],
                    "status": status,
                    "fill_count": fill,
                    "remaining": remaining,
                    "order_id": order.get("order_id", ""),
                    "settled": False,
                    "settlement_result": None,
                    "realized_pnl": None,
                })
            except Exception as e:
                print("    {} | ERROR: {}".format(sig["ticker"], e))

    # 7. Summary
    bal2 = client.get_balance()
    if live:
        print("\n  Balance: ${:.2f} -> ${:.2f}".format(balance, bal2.get("balance", 0) / 100.0))


def run_reconcile(client):
    """Reconcile settled trades with NWS CLI data."""
    import httpx

    trades = load_trade_log()
    unsettled = [t for t in trades if not t.get("settled")]

    if not unsettled:
        print("  No unsettled trades.")
        return

    print("  {} unsettled trades to check".format(len(unsettled)))

    # Load NWS CLI data
    nws = {}
    for fp in NWS_DIR.glob("*.json"):
        city = fp.stem.replace("_", " ")
        with open(fp) as f:
            data = json.load(f)
        for r in data:
            if r["high_f"] is not None:
                try:
                    nws.setdefault(city, {})[r["date"]] = int(r["high_f"])
                except (ValueError, TypeError):
                    pass

    # Check each unsettled trade
    settled_count = 0
    total_pnl = 0

    for trade in unsettled:
        target = trade.get("target_date", "")
        city = trade.get("city", "")
        ticker = trade.get("ticker", "")

        # Check if NWS CLI data available
        nws_high = nws.get(city, {}).get(target)
        if nws_high is None:
            # Try to fetch fresh
            try:
                station_map = {
                    "NYC": "KNYC", "Chicago": "KMDW", "Miami": "KMIA",
                    "Austin": "KAUS", "Denver": "KDEN", "Houston": "KHOU",
                    "Atlanta": "KATL", "Phoenix": "KPHX", "Seattle": "KSEA",
                    "Los Angeles": "KLAX", "Minneapolis": "KMSP",
                    "San Francisco": "KSFO", "Dallas": "KDFW",
                    "Las Vegas": "KLAS", "Washington DC": "KDCA",
                    "Boston": "KBOS", "Philadelphia": "KPHL",
                    "New Orleans": "KMSY", "Oklahoma City": "KOKC",
                    "San Antonio": "KSAT",
                }
                station = station_map.get(city)
                if station:
                    year = int(target[:4])
                    resp = httpx.get("https://mesonet.agron.iastate.edu/json/cli.py",
                                     params={"station": station, "year": year, "fmt": "json"},
                                     timeout=15)
                    for r in resp.json().get("results", []):
                        if r.get("valid") == target and r.get("high") is not None:
                            try:
                                nws_high = int(r["high"])
                            except (ValueError, TypeError):
                                pass
                            break
            except Exception:
                pass

        if nws_high is None:
            print("    {} {} — NWS data not yet available".format(ticker, target))
            continue

        # Determine settlement
        # Parse midpoint from ticker (e.g., KXHIGHNY-26MAR24-B46.5 -> 46.5)
        parts = ticker.split("-")
        bracket_part = parts[-1] if len(parts) >= 3 else ""
        try:
            midpoint = float(bracket_part[1:])  # strip 'B'
        except (ValueError, IndexError):
            print("    {} — cannot parse midpoint".format(ticker))
            continue

        lo = int(midpoint)
        hi = int(midpoint) + 1
        yes_settled = nws_high == lo or nws_high == hi
        no_won = not yes_settled

        # Compute PnL
        n = trade.get("n_contracts", 0)
        cost = trade.get("cost", 0)
        fee = trade.get("fee", 0)
        if no_won:
            pnl = n * 1.0 - cost - fee
        else:
            pnl = -cost - fee

        total_pnl += pnl
        settled_count += 1

        result = "WON" if no_won else "LOST"
        print("    {} {} NWS={} bracket=[{},{}] {} PnL=${:.2f}".format(
            ticker, target, nws_high, lo, hi, result, pnl))

        # Update trade record
        trade["settled"] = True
        trade["settlement_result"] = "no" if no_won else "yes"
        trade["nws_high"] = nws_high
        trade["realized_pnl"] = pnl

    # Rewrite trade log
    log_file = DATA_DIR / "trades.jsonl"
    with open(log_file, "w") as f:
        for t in trades:
            f.write(json.dumps(t, default=str) + "\n")

    print("\n  Settled: {} trades | Total PnL: ${:.2f}".format(settled_count, total_pnl))

    # Running PnL summary
    all_settled = [t for t in trades if t.get("settled")]
    if all_settled:
        total = sum(t.get("realized_pnl", 0) for t in all_settled)
        wins = sum(1 for t in all_settled if t.get("realized_pnl", 0) > 0)
        print("  Running total: {} settled, {} wins ({:.1f}%), PnL=${:.2f}".format(
            len(all_settled), wins, wins/len(all_settled)*100, total))


# ═══════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UWAM V2 Signal Runner")
    parser.add_argument("--live", action="store_true", help="Execute orders (default: dry run)")
    parser.add_argument("--reconcile", action="store_true", help="Reconcile settled trades")
    parser.add_argument("--target", type=str, help="Target date YYYY-MM-DD (default: smart selection)")
    args = parser.parse_args()

    # Load env
    env = load_env(ROOT / ".env")
    pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
    env.update({k: v for k, v in pred_env.items() if k not in env})

    mode = "trade" if args.live else "read"
    client = KalshiClient.from_env(env, mode=mode)

    now_et = datetime.now(ET)

    print("=" * 100)
    print("  UWAM V2 — MARKET MISPRICING SIGNAL")
    print("  Time: {}".format(now_et.strftime("%I:%M:%S %p ET, %A %B %d")))
    print("  Mode: {}".format("LIVE" if args.live else "DRY RUN"))
    print("  Strategy: B-brackets, YES 5-25c, NO side, $50 notional, passive -1c")
    print("  Excluded: {}".format(", ".join(sorted(CITY_EXCLUDE))))
    print("=" * 100)

    if args.reconcile:
        run_reconcile(client)
    else:
        # Smart target date selection
        if args.target:
            target = date.fromisoformat(args.target)
        else:
            hour = now_et.hour
            if hour < 12:
                # Morning: trade today's contracts (AM window)
                target = date.today()
                print("  Window: AM (today's contracts)")
            else:
                # Afternoon/evening: trade tomorrow's contracts (PM window)
                target = date.today() + timedelta(days=1)
                print("  Window: PM (tomorrow's contracts)")

        print("  Target: {}".format(target))
        run_signal(client, target, live=args.live)

    print("\n" + "=" * 100)
