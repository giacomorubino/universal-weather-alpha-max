#!/usr/bin/env python3
"""Check all current positions, orders, and P&L."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient

ROOT = Path(__file__).resolve().parents[1]
env = load_env(ROOT / ".env")
pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
env.update({k: v for k, v in pred_env.items() if k not in env})
client = KalshiClient.from_env(env, mode="trade")

bal = client.get_balance()
print(f"Balance: ${bal.get('balance', 0) / 100:.2f}")

# Get all orders
resp = client.get_orders()
orders = resp.get("orders", [])

# Group by date
mar16 = [o for o in orders if "26MAR16" in o.get("ticker", "")]
mar17 = [o for o in orders if "26MAR17" in o.get("ticker", "")]

def analyze_date(label, date_orders):
    if not date_orders:
        print(f"\n  {label}: no orders")
        return

    print(f"\n{'='*110}")
    print(f"  {label} — {len(date_orders)} orders")
    print(f"{'='*110}")

    print(f"  {'Ticker':<34s} {'Side':>4s} {'Status':<10s} {'Init':>5s} {'Fill':>5s} {'Rest':>5s} "
          f"{'Price':>7s} {'FillCost':>9s} {'Fees':>6s}")
    print(f"  {'-'*100}")

    total_fill_cost = 0
    total_fees = 0
    total_filled = 0
    total_resting = 0
    by_ticker = {}

    for o in sorted(date_orders, key=lambda x: x.get("ticker", "")):
        ticker = o.get("ticker", "")
        side = o.get("side", "")
        status = o.get("status", "")
        initial = int(float(o.get("initial_count_fp", 0)))
        filled = int(float(o.get("fill_count_fp", 0)))
        remaining = int(float(o.get("remaining_count_fp", 0)))
        no_price = o.get("no_price_dollars", "")
        yes_price = o.get("yes_price_dollars", "")
        fill_cost = float(o.get("taker_fill_cost_dollars", 0))
        fees = float(o.get("taker_fees_dollars", 0))

        total_fill_cost += fill_cost
        total_fees += fees
        total_filled += filled
        total_resting += remaining

        # Track per ticker
        if ticker not in by_ticker:
            by_ticker[ticker] = {"filled": 0, "resting": 0, "cost": 0, "fees": 0,
                                 "no_price": no_price, "yes_price": yes_price}
        by_ticker[ticker]["filled"] += filled
        by_ticker[ticker]["resting"] += remaining
        by_ticker[ticker]["cost"] += fill_cost
        by_ticker[ticker]["fees"] += fees

        if filled > 0 or remaining > 0:
            print(f"  {ticker:<34s} {side:>4s} {status:<10s} {initial:>5d} {filled:>5d} {remaining:>5d} "
                  f"NO={no_price:>6s} ${fill_cost:>8.2f} ${fees:>5.2f}")

    print(f"  {'-'*100}")
    print(f"  Total filled: {total_filled} | Resting: {total_resting} | "
          f"Cost: ${total_fill_cost:.2f} | Fees: ${total_fees:.2f}")

    # Check settlements
    print(f"\n  Settlement check:")
    settled_pnl = 0
    n_settled = 0
    n_pending = 0

    for ticker, info in sorted(by_ticker.items()):
        if info["filled"] == 0:
            continue
        try:
            market = client.get_market(ticker)
            result = market.get("result", "")
            yes_p = float(info["yes_price"]) if info["yes_price"] else 0
            no_p = float(info["no_price"]) if info["no_price"] else 0
            n = info["filled"]
            cost = info["cost"]
            fees = info["fees"]

            if result == "no":
                # NO wins: we get $1 per contract
                pnl = n * 1.0 - cost - fees
                settled_pnl += pnl
                n_settled += 1
                print(f"    {ticker:<34s} {n:>4d}x  RESULT=NO  WIN   "
                      f"revenue=${n:.2f} cost=${cost:.2f} fee=${fees:.2f} PnL=${pnl:>+.2f}")
            elif result == "yes":
                # YES wins: we lose our cost
                pnl = -cost - fees
                settled_pnl += pnl
                n_settled += 1
                print(f"    {ticker:<34s} {n:>4d}x  RESULT=YES LOSS  "
                      f"revenue=$0.00 cost=${cost:.2f} fee=${fees:.2f} PnL=${pnl:>+.2f}")
            else:
                n_pending += 1
                print(f"    {ticker:<34s} {n:>4d}x  PENDING    cost=${cost:.2f} fee=${fees:.2f}")
        except Exception as e:
            print(f"    {ticker:<34s} ERROR: {e}")

    if n_settled > 0:
        print(f"\n  Settled: {n_settled} tickers | PnL: ${settled_pnl:+.2f}")
    if n_pending > 0:
        print(f"  Pending: {n_pending} tickers")

analyze_date("MARCH 16 (today)", mar16)
analyze_date("MARCH 17 (tomorrow)", mar17)

print(f"\n{'='*110}")
print(f"  ACCOUNT SUMMARY")
print(f"{'='*110}")
print(f"  Balance: ${bal.get('balance', 0) / 100:.2f}")
print(f"  Starting bankroll: $969.54")
print(f"  Implied P&L: ${bal.get('balance', 0) / 100 - 969.54:+.2f}")
print(f"{'='*110}")
