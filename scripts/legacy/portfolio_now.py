#!/usr/bin/env python3
"""Current portfolio value = cash + market value of all open positions."""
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

cash = client.get_balance().get("balance", 0) / 100

# Get actual open positions from portfolio endpoint
positions_resp = client.get_positions()
positions = positions_resp.get("market_positions", [])

print(f"Cash: ${cash:.2f}")
print(f"Open positions: {len(positions)}")

total_position_value = 0
mar17_cost = 0
mar17_value = 0

if positions:
    print(f"\n  {'Ticker':<34s} {'Side':>4s} {'Qty':>5s} {'AvgCost':>8s} {'NoBid':>6s} {'Mark':>8s} {'PnL':>8s}")
    print(f"  {'-'*80}")

    for p in sorted(positions, key=lambda x: x.get("ticker", "")):
        ticker = p.get("ticker", "")
        # Kalshi positions: positive quantity = long that side
        no_qty = int(float(p.get("no_quantity_fp", 0) or 0))
        yes_qty = int(float(p.get("yes_quantity_fp", 0) or 0))
        # We buy NO, so no_qty should be positive
        qty = no_qty if no_qty > 0 else -yes_qty
        if qty == 0:
            continue

        # Average cost
        total_cost_d = float(p.get("total_cost_dollars", 0) or 0)
        avg_cost = total_cost_d / qty if qty > 0 else 0

        # Current market value: get NO bid
        try:
            market = client.get_market(ticker)
            no_bid_d = market.get("no_bid_dollars")
            result = market.get("result", "")

            if result == "no":
                mark_per = 1.0  # NO wins, worth $1
            elif result == "yes":
                mark_per = 0.0  # YES wins, worth $0
            elif no_bid_d:
                mark_per = float(no_bid_d)
            else:
                mark_per = avg_cost  # fallback

            mark = qty * mark_per
            pnl = mark - total_cost_d
            total_position_value += mark

            if "26MAR17" in ticker:
                mar17_cost += total_cost_d
                mar17_value += mark

            side = "NO" if no_qty > 0 else "YES"
            print(f"  {ticker:<34s} {side:>4s} {qty:>5d} ${avg_cost:>7.4f} ${mark_per:>5.2f} ${mark:>7.2f} ${pnl:>+7.2f}")
            time.sleep(0.05)
        except Exception as e:
            print(f"  {ticker:<34s} ERROR: {e}")
            total_position_value += total_cost_d

portfolio = cash + total_position_value

print(f"\n{'='*60}")
print(f"  PORTFOLIO VALUE")
print(f"{'='*60}")
print(f"  Cash:             ${cash:.2f}")
print(f"  Position value:   ${total_position_value:.2f}")
print(f"  PORTFOLIO TOTAL:  ${portfolio:.2f}")
print(f"  Starting:         $969.54")
print(f"  Total return:     ${portfolio - 969.54:+.2f} ({(portfolio/969.54-1)*100:+.1f}%)")

print(f"\n  MAR 17 ALLOCATION")
print(f"  Mar 17 at cost:   ${mar17_cost:.2f}")
print(f"  Mar 17 at mark:   ${mar17_value:.2f}")
print(f"  Target (5x2%):    ${portfolio * 0.02 * 5:.2f} ({10}% of ${portfolio:.2f})")
print(f"  Gap:              ${portfolio * 0.10 - mar17_cost:+.2f}")
print(f"{'='*60}")
