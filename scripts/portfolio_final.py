#!/usr/bin/env python3
"""Portfolio value from Kalshi's own calculation + Mar 17 allocation check."""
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
portfolio = bal.get("portfolio_value", 0) / 100
positions_value = portfolio - cash

print(f"{'='*60}")
print(f"  PORTFOLIO (from Kalshi)")
print(f"{'='*60}")
print(f"  Cash:              ${cash:.2f}")
print(f"  Positions value:   ${positions_value:.2f}")
print(f"  PORTFOLIO TOTAL:   ${portfolio:.2f}")
print(f"  Starting:          $969.54")
print(f"  Return:            ${portfolio - 969.54:+.2f} ({(portfolio/969.54-1)*100:+.1f}%)")

# Get Mar 17 positions
resp = client.get_positions()
positions = resp.get("market_positions", [])

mar17_exposure = 0
mar17_count = 0
mar17_tickers = 0

print(f"\n  Mar 17 positions:")
print(f"  {'Ticker':<34s} {'Qty':>5s} {'Exposure':>10s} {'Fees':>6s}")
print(f"  {'-'*58}")

for p in sorted(positions, key=lambda x: x.get("ticker", "")):
    ticker = p.get("ticker", "")
    if "26MAR17" not in ticker:
        continue
    qty = abs(int(float(p.get("position_fp", 0))))
    exposure = float(p.get("market_exposure_dollars", 0))
    fees = float(p.get("fees_paid_dollars", 0))

    mar17_exposure += exposure
    mar17_count += qty
    mar17_tickers += 1

    print(f"  {ticker:<34s} {qty:>5d} ${exposure:>9.2f} ${fees:>5.2f}")

print(f"  {'-'*58}")
print(f"  Total: {mar17_tickers} tickers, {mar17_count} contracts, ${mar17_exposure:.2f} exposure")

# Allocation check against PORTFOLIO value
target_per_trade = portfolio * 0.02
target_total = target_per_trade * 5

print(f"\n  ALLOCATION CHECK (vs portfolio ${portfolio:.2f})")
print(f"  {'-'*45}")
print(f"  Per trade target:  ${target_per_trade:.2f} (2.0%)")
print(f"  5-trade target:    ${target_total:.2f} (10.0%)")
print(f"  Mar 17 allocated:  ${mar17_exposure:.2f} ({mar17_exposure/portfolio*100:.1f}%)")
print(f"  Gap:               ${target_total - mar17_exposure:+.2f}")

if mar17_exposure < target_total * 0.9:
    room = target_total - mar17_exposure
    print(f"\n  ROOM FOR MORE: ${room:.2f} available")
    print(f"  That's ~{int(room / target_per_trade)} more trades at ${target_per_trade:.2f} each")
elif mar17_exposure > target_total * 1.1:
    print(f"\n  OVERFILLED by ${mar17_exposure - target_total:.2f}")
else:
    print(f"\n  ON TARGET")

print(f"{'='*60}")
