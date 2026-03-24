#!/usr/bin/env python3
"""Correct Mar 16 P&L using positions endpoint (actual exposure, not just taker fills)."""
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

bal = client.get_balance()
cash = bal.get("balance", 0) / 100
portfolio = bal.get("portfolio_value", 0) / 100

# Use event_positions for total cost per event
pos_resp = client.get_positions()
market_positions = pos_resp.get("market_positions", [])

print("=" * 100)
print("  MARCH 16 — CORRECTED P&L (using actual exposure)")
print("=" * 100)
print()

wins = 0
losses = 0
total_pnl = 0
total_exposure = 0
total_fees = 0

print(f"  {'Ticker':<34s} {'Qty':>4s} {'Exposure':>9s} {'Fee':>6s} {'Revenue':>8s} {'PnL':>8s} {'Result'}")
print(f"  {'-'*82}")

for p in sorted(market_positions, key=lambda x: x.get("ticker", "")):
    ticker = p.get("ticker", "")
    if "26MAR16" not in ticker:
        continue

    qty = abs(int(float(p.get("position_fp", 0))))
    exposure = float(p.get("market_exposure_dollars", 0))
    fees = float(p.get("fees_paid_dollars", 0))
    realized = float(p.get("realized_pnl_dollars", 0))

    if qty == 0 and exposure == 0:
        continue

    # Get settlement result
    market = client.get_market(ticker)
    result = market.get("result", "")
    exp_val = market.get("expiration_value", "")

    parts = ticker.split("-")
    mid = float(parts[2][1:])

    if result == "no":
        # NO wins: we get $1 per contract
        revenue = qty * 1.0
        pnl = revenue - exposure - fees
        wl = "WIN"
        wins += 1
    elif result == "yes":
        # YES wins: we lose exposure
        revenue = 0
        pnl = -exposure - fees
        wl = "LOSS"
        losses += 1
    else:
        revenue = 0
        pnl = 0
        wl = "PEND"

    total_pnl += pnl
    total_exposure += exposure
    total_fees += fees

    print(f"  {ticker:<34s} {qty:>4d} ${exposure:>8.2f} ${fees:>5.2f} ${revenue:>7.2f} ${pnl:>+7.2f} {wl}")
    time.sleep(0.03)

print(f"  {'-'*82}")
print(f"  Wins: {wins}  Losses: {losses}  Hit: {wins}/{wins+losses} ({wins/(wins+losses)*100:.0f}%)")
print(f"  Total exposure: ${total_exposure:.2f}")
print(f"  Total fees:     ${total_fees:.2f}")
print(f"  NET PnL:        ${total_pnl:+.2f}")
print()
print(f"  Cash now:       ${cash:.2f}")
print(f"  Portfolio now:  ${portfolio:.2f}")
print(f"  Starting:       $969.54")
print("=" * 100)
