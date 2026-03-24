#!/usr/bin/env python3
"""Check Mar 17 allocation vs target sizing."""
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
balance = bal.get("balance", 0) / 100
print(f"Cash balance: ${balance:.2f}")

resp = client.get_orders()
orders = resp.get("orders", [])

mar17 = [o for o in orders if "26MAR17" in o.get("ticker", "")
         and o.get("status") in ("resting", "executed")]

total_cost = 0
total_fees = 0
total_filled = 0
tickers = {}

print(f"\nMar 17 positions:")
print(f"  {'Ticker':<34s} {'Fill':>5s} {'Cost':>8s} {'Fee':>6s} {'NO':>6s}")
print(f"  {'-'*62}")

for o in sorted(mar17, key=lambda x: x.get("ticker", "")):
    ticker = o["ticker"]
    filled = int(float(o.get("fill_count_fp", 0)))
    cost = float(o.get("taker_fill_cost_dollars", 0))
    fees = float(o.get("taker_fees_dollars", 0))
    no_p = o.get("no_price_dollars", "")

    if ticker not in tickers:
        tickers[ticker] = {"filled": 0, "cost": 0, "fees": 0, "no_p": no_p}
    tickers[ticker]["filled"] += filled
    tickers[ticker]["cost"] += cost
    tickers[ticker]["fees"] += fees

    total_cost += cost
    total_fees += fees
    total_filled += filled

for ticker in sorted(tickers):
    d = tickers[ticker]
    print(f"  {ticker:<34s} {d['filled']:>5d} ${d['cost']:>7.2f} ${d['fees']:>5.2f} {d['no_p']:>6s}")

print(f"  {'-'*62}")
print(f"  Total: {total_filled} contracts, ${total_cost:.2f} cost, ${total_fees:.2f} fees")

# Allocation analysis
BANKROLL = 969.54
TARGET_PCT = 2.0  # per trade
N_TRADES = 5
target_total = BANKROLL * TARGET_PCT / 100 * N_TRADES
target_per_trade = BANKROLL * TARGET_PCT / 100

allocated = total_cost + total_fees
per_trade_actual = allocated / len(tickers) if tickers else 0

print(f"\n  ALLOCATION ANALYSIS")
print(f"  {'-'*50}")
print(f"  Bankroll:           ${BANKROLL:.2f}")
print(f"  Target per trade:   ${target_per_trade:.2f} (2.0% of bankroll)")
print(f"  Target total (5x):  ${target_total:.2f} ({N_TRADES * TARGET_PCT:.0f}% of bankroll)")
print(f"  Actual allocated:   ${allocated:.2f} ({allocated/BANKROLL*100:.1f}% of bankroll)")
print(f"  Actual per ticker:  ${per_trade_actual:.2f} (across {len(tickers)} tickers)")
print(f"  Shortfall:          ${target_total - allocated:.2f}")

if allocated < target_total * 0.8:
    print(f"\n  UNDERFILLED — need ${target_total - allocated:.2f} more to reach target")
    print(f"  Room for {int((target_total - allocated) / target_per_trade)} more trades at ${target_per_trade:.2f} each")
elif allocated > target_total * 1.2:
    print(f"\n  OVERFILLED — ${allocated - target_total:.2f} above target")
else:
    print(f"\n  ON TARGET")
