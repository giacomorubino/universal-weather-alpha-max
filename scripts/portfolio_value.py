#!/usr/bin/env python3
"""True portfolio value: cash + positions at market value."""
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
cash = bal.get("balance", 0) / 100

# Get all positions
resp = client.get_orders()
orders = resp.get("orders", [])

# Aggregate by ticker (may have multiple orders per ticker)
positions = {}
for o in orders:
    ticker = o.get("ticker", "")
    status = o.get("status", "")
    if status not in ("resting", "executed"):
        continue
    filled = int(float(o.get("fill_count_fp", 0)))
    cost = float(o.get("taker_fill_cost_dollars", 0))
    fees = float(o.get("taker_fees_dollars", 0))
    no_p = o.get("no_price_dollars", "")

    if filled == 0:
        continue

    if ticker not in positions:
        positions[ticker] = {"filled": 0, "cost": 0, "fees": 0, "no_price": no_p}
    positions[ticker]["filled"] += filled
    positions[ticker]["cost"] += cost
    positions[ticker]["fees"] += fees

# Get current market value for each position
total_market_value = 0
total_cost = 0
total_fees = 0

mar16 = {}
mar17 = {}

for ticker, pos in sorted(positions.items()):
    try:
        market = client.get_market(ticker)
        # Current NO price (what we could sell at / what it's worth)
        no_bid_d = market.get("no_bid_dollars")
        no_ask_d = market.get("no_ask_dollars")
        result = market.get("result", "")

        if result == "no":
            # Settled NO wins — each contract worth $1
            mark = pos["filled"] * 1.0
        elif result == "yes":
            # Settled YES wins — worth $0
            mark = 0
        elif no_bid_d:
            # Mark to NO bid (conservative — what we could actually sell at)
            mark = pos["filled"] * float(no_bid_d)
        else:
            # Fallback to cost
            mark = pos["cost"]

        total_market_value += mark
        total_cost += pos["cost"]
        total_fees += pos["fees"]

        pnl = mark - pos["cost"] - pos["fees"]
        settled = "SETTLED" if result else "OPEN"

        entry = {
            "filled": pos["filled"], "cost": pos["cost"], "fees": pos["fees"],
            "mark": mark, "pnl": pnl, "result": result, "settled": settled
        }

        if "26MAR16" in ticker:
            mar16[ticker] = entry
        elif "26MAR17" in ticker:
            mar17[ticker] = entry

    except Exception as e:
        print(f"  ERROR {ticker}: {e}")
        total_market_value += pos["cost"]
        total_cost += pos["cost"]
        total_fees += pos["fees"]

import time
time.sleep(0.05)

# Print
def print_group(label, group):
    if not group:
        return
    g_cost = sum(d["cost"] for d in group.values())
    g_fees = sum(d["fees"] for d in group.values())
    g_mark = sum(d["mark"] for d in group.values())
    g_pnl = sum(d["pnl"] for d in group.values())
    g_filled = sum(d["filled"] for d in group.values())

    print(f"\n  {label} — {len(group)} tickers, {g_filled} contracts")
    print(f"  {'Ticker':<34s} {'Fill':>5s} {'Cost':>8s} {'Mark':>8s} {'PnL':>8s} {'Status':<8s}")
    print(f"  {'-'*75}")
    for ticker in sorted(group):
        d = group[ticker]
        print(f"  {ticker:<34s} {d['filled']:>5d} ${d['cost']:>7.2f} ${d['mark']:>7.2f} "
              f"${d['pnl']:>+7.2f} {d['settled']:<8s}")
    print(f"  {'-'*75}")
    print(f"  Subtotal: cost=${g_cost:.2f}  mark=${g_mark:.2f}  PnL=${g_pnl:+.2f}")

print_group("MARCH 16", mar16)
print_group("MARCH 17", mar17)

portfolio_value = cash + total_market_value
unrealized_pnl = total_market_value - total_cost - total_fees

STARTING = 969.54
total_return = portfolio_value - STARTING

print(f"\n{'='*60}")
print(f"  PORTFOLIO SUMMARY")
print(f"{'='*60}")
print(f"  Cash:              ${cash:.2f}")
print(f"  Position value:    ${total_market_value:.2f}")
print(f"  Portfolio value:   ${portfolio_value:.2f}")
print(f"  Starting bankroll: ${STARTING:.2f}")
print(f"  Total return:      ${total_return:+.2f} ({total_return/STARTING*100:+.1f}%)")
print(f"  Total cost:        ${total_cost:.2f}")
print(f"  Total fees:        ${total_fees:.2f}")
print(f"  Unrealized PnL:    ${unrealized_pnl:+.2f}")

# Mar 17 allocation check
mar17_allocated = sum(d["cost"] + d["fees"] for d in mar17.values())
print(f"\n  Mar 17 allocation: ${mar17_allocated:.2f} ({mar17_allocated/portfolio_value*100:.1f}% of portfolio)")
target = portfolio_value * 0.02 * 5
print(f"  Target (5x 2.0%):  ${target:.2f} ({5*2.0:.0f}% of portfolio)")
print(f"  Gap:               ${target - mar17_allocated:+.2f}")
print(f"{'='*60}")
