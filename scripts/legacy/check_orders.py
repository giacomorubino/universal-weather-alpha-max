#!/usr/bin/env python3
"""Check resting orders + spread analysis for crossing decisions."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient

ROOT = Path(__file__).resolve().parents[1]

env = load_env(ROOT / ".env")
pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
env.update({k: v for k, v in pred_env.items() if k not in env})
client = KalshiClient.from_env(env, mode="trade")

# Get all recent orders for Mar 16
resp = client.get_orders()
our_orders = [o for o in resp.get("orders", [])
              if "26MAR16" in o.get("ticker", "")
              and o.get("action") == "buy"
              and o.get("side") == "no"
              and o.get("status") in ("resting", "executed")]

print("=" * 110)
print("  UWAM ORDER STATUS + SPREAD CROSSING ANALYSIS")
print("=" * 110)
print()
hdr = (f"  {'#':>2s}  {'Ticker':<28s} {'Stat':<8s} "
       f"{'Fill':>5s} {'Rest':>5s} {'OurNO':>6s}  "
       f"{'NObid':>6s} {'NOask':>6s} {'Spd':>3s}  {'E[PnL]/ct':>10s}  {'Recommendation':<25s}")
print(hdr)
print(f"  {'-' * 106}")

cross_candidates = []

for i, o in enumerate(our_orders[:10]):
    ticker = o["ticker"]
    status = o["status"]
    initial = int(float(o.get("initial_count_fp", 0)))
    filled = int(float(o.get("fill_count_fp", 0)))
    remaining = int(float(o.get("remaining_count_fp", 0)))
    our_no = float(o.get("no_price_dollars", 0))
    our_yes = float(o.get("yes_price_dollars", 0))

    # Get orderbook
    time.sleep(0.1)
    ob = client.get_orderbook(ticker, depth=5)
    ob_fp = ob.get("orderbook_fp", {})
    yes_levels = ob_fp.get("yes_dollars", [])
    no_levels = ob_fp.get("no_dollars", [])

    # Best NO bid = highest price someone will pay for NO
    no_bid = float(no_levels[-1][0]) if no_levels else 0.0
    no_bid_size = int(float(no_levels[-1][1])) if no_levels else 0

    # Best NO ask = 1 - best_yes_bid (to buy NO, you sell YES to the best YES bidder)
    no_ask = (1.0 - float(yes_levels[-1][0])) if yes_levels else 1.0
    no_ask_size = int(float(yes_levels[-1][1])) if yes_levels else 0

    spread = int(round((no_ask - no_bid) * 100))

    # Edge analysis at the crossing price (no_ask)
    cross_yes = 1.0 - no_ask
    cross_no = no_ask
    fee_per = 0.07 * cross_yes * (1 - cross_yes)
    expected_pnl = 0.77 * cross_yes - 0.23 * cross_no - fee_per

    if status == "executed" or remaining == 0:
        action = f"DONE ({filled}x filled)"
    elif expected_pnl > 0.01:
        action = f"CROSS @ ${no_ask:.2f} (+${expected_pnl:.3f}/ct)"
        cross_candidates.append({
            "ticker": ticker, "remaining": remaining,
            "no_ask": no_ask, "no_ask_size": no_ask_size,
            "expected_pnl": expected_pnl, "our_no": our_no,
            "order_id": o.get("order_id", ""),
        })
    elif expected_pnl > 0:
        action = f"MARGINAL (+${expected_pnl:.4f}/ct)"
    else:
        action = f"NO EDGE at ${no_ask:.2f}"

    print(f"  {i+1:>2d}  {ticker:<28s} {status:<8s} "
          f"{filled:>5d} {remaining:>5d} ${our_no:.2f}  "
          f"${no_bid:.2f}  ${no_ask:.2f}  {spread:>3d}  "
          f"${expected_pnl:>9.4f}  {action}")

# Summary
bal = client.get_balance()
total_filled = sum(int(float(o.get("fill_count_fp", 0))) for o in our_orders[:10])
total_remaining = sum(int(float(o.get("remaining_count_fp", 0))) for o in our_orders[:10])
total_cost = sum(float(o.get("taker_fill_cost_dollars", 0)) for o in our_orders[:10])
total_fees = sum(float(o.get("taker_fees_dollars", 0)) for o in our_orders[:10])

print()
print(f"  Balance: ${bal.get('balance', 0) / 100:.2f}")
print(f"  Filled so far: {total_filled} contracts | Still resting: {total_remaining} contracts")
print(f"  Cost: ${total_cost:.2f} | Fees: ${total_fees:.2f}")

if cross_candidates:
    print()
    print("=" * 110)
    print("  RECOMMENDED CROSSES (positive expected edge after fees)")
    print("=" * 110)
    total_cross_cost = 0
    for c in cross_candidates:
        cross_cost = c["remaining"] * c["no_ask"]
        total_cross_cost += cross_cost
        available = min(c["remaining"], c["no_ask_size"])
        print(f"  {c['ticker']:<28s}  {c['remaining']:>4d} remaining  "
              f"cross @ ${c['no_ask']:.2f}  "
              f"E[PnL]=${c['expected_pnl']:.3f}/ct  "
              f"available={available}  "
              f"cost=${cross_cost:.2f}")
    print(f"\n  Total cross cost: ${total_cross_cost:.2f}")
    print(f"  To cross: cancel resting orders, resubmit at the NO ask prices above")
else:
    print("\n  No profitable crossing opportunities found.")

print("=" * 110)
