#!/usr/bin/env python3
"""Quick market price check for all Mar 22 positions — no ensemble needed."""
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
print("Balance: ${:.2f}".format(bal.get("balance", 0) / 100.0))
print()

# Our entry prices (from execution logs)
entries = {
    "KXHIGHAUS-26MAR22-B90.5":  {"city": "Austin",       "entry_no": 0.75, "qty": 67, "entry_frac": 0.740},
    "KXHIGHTDAL-26MAR22-B91.5": {"city": "Dallas",       "entry_no": 0.72, "qty": 69, "entry_frac": 0.700},
    "KXHIGHTDC-26MAR22-B82.5":  {"city": "Washington",   "entry_no": 0.78, "qty": 68, "entry_frac": 0.580},
    "KXHIGHPHIL-26MAR22-B73.5": {"city": "Philadelphia", "entry_no": 0.72, "qty": 69, "entry_frac": 0.640},
}

print("MARKET PRICE CHECK — Mar 22 Positions")
print("If YES price moved UP significantly from entry, market disagrees with our signal")
print("=" * 100)
print("{:<34s} {:<14s} {:>7s} {:>7s} {:>7s} {:>7s} {:>8s} {:>6s}".format(
    "Ticker", "City", "YES_bid", "YES_ask", "NO_bid", "Sprd", "vs Entry", "P&L/ct"))
print("-" * 100)

for ticker, info in entries.items():
    try:
        m = client.get_market(ticker)
        yb = m.get("yes_bid_dollars")
        ya = m.get("yes_ask_dollars")
        vol = int(float(m.get("volume_fp", "0") or "0"))

        if yb and ya:
            yb_f = float(yb)
            ya_f = float(ya)
            no_bid = (100 - int(round(ya_f * 100))) / 100.0
            no_ask = (100 - int(round(yb_f * 100))) / 100.0
            spread = int(round((no_ask - no_bid) * 100))

            # PnL per contract: if we bought NO at entry_no, current exit at no_bid
            pnl_per = no_bid - info["entry_no"]
            total_pnl = pnl_per * info["qty"]

            # Price movement
            entry_yes = 1.0 - info["entry_no"]
            yes_move = yb_f - entry_yes
            direction = "UP" if yes_move > 0.02 else ("DOWN" if yes_move < -0.02 else "FLAT")

            print("{:<34s} {:<14s} ${:.2f}   ${:.2f}   ${:.2f}   {}c    {:>5s}   ${:.2f}".format(
                ticker, info["city"], yb_f, ya_f, no_bid, spread, direction,
                pnl_per))

            if yb_f > 0.30:
                print("  *** YES bid {}c > 30c — OUTSIDE OUR UNIVERSE, consider exit ***".format(
                    int(round(yb_f * 100))))
            elif yb_f > 0.20:
                print("  CAUTION: YES bid rising ({}c), but still within range".format(
                    int(round(yb_f * 100))))
            else:
                print("  OK: YES still cheap ({}c) — signal intact from market perspective".format(
                    int(round(yb_f * 100))))
        else:
            print("{:<34s} {:<14s} no quote available".format(ticker, info["city"]))
    except Exception as e:
        print("{:<34s} {:<14s} ERROR: {}".format(ticker, info["city"], e))

print("=" * 100)
