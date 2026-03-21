#!/usr/bin/env python3
"""Correct portfolio value — only count our UWAM Mar 16 + Mar 17 positions."""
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
print(f"Cash: ${cash:.2f}")

# Get ALL orders — how many are there total?
resp = client.get_orders()
all_orders = resp.get("orders", [])
print(f"Total orders returned: {len(all_orders)}")

# Count by date prefix
date_counts = {}
for o in all_orders:
    ticker = o.get("ticker", "")
    status = o.get("status", "")
    filled = int(float(o.get("fill_count_fp", 0)))
    if filled == 0:
        continue
    # Extract date from ticker
    parts = ticker.split("-")
    if len(parts) >= 2:
        date_part = parts[1]  # e.g., "26MAR16"
    else:
        date_part = "unknown"
    if date_part not in date_counts:
        date_counts[date_part] = {"orders": 0, "filled": 0, "cost": 0}
    date_counts[date_part]["orders"] += 1
    date_counts[date_part]["filled"] += filled
    date_counts[date_part]["cost"] += float(o.get("taker_fill_cost_dollars", 0))

print(f"\nOrders by date (with fills):")
for dp in sorted(date_counts):
    d = date_counts[dp]
    print(f"  {dp}: {d['orders']} orders, {d['filled']} contracts, ${d['cost']:.2f} cost")

# Now just our UWAM trades (Mar 16 + Mar 17)
print(f"\n{'='*70}")
print(f"  UWAM POSITIONS ONLY")
print(f"{'='*70}")

uwam_cost = 0
uwam_fees = 0
uwam_contracts = 0

for date_str in ["26MAR16", "26MAR17"]:
    date_orders = [o for o in all_orders
                   if date_str in o.get("ticker", "")
                   and int(float(o.get("fill_count_fp", 0))) > 0]

    # Aggregate by ticker
    tickers = {}
    for o in date_orders:
        t = o["ticker"]
        if t not in tickers:
            tickers[t] = {"filled": 0, "cost": 0, "fees": 0}
        tickers[t]["filled"] += int(float(o.get("fill_count_fp", 0)))
        tickers[t]["cost"] += float(o.get("taker_fill_cost_dollars", 0))
        tickers[t]["fees"] += float(o.get("taker_fees_dollars", 0))

    subtotal_cost = sum(d["cost"] for d in tickers.values())
    subtotal_fees = sum(d["fees"] for d in tickers.values())
    subtotal_filled = sum(d["filled"] for d in tickers.values())

    print(f"\n  {date_str}: {len(tickers)} tickers, {subtotal_filled} contracts")
    print(f"  Cost: ${subtotal_cost:.2f} | Fees: ${subtotal_fees:.2f}")

    uwam_cost += subtotal_cost
    uwam_fees += subtotal_fees
    uwam_contracts += subtotal_filled

# Max possible value: every contract settles NO = $1
max_value = uwam_contracts * 1.0
# Min possible value: every contract settles YES = $0
min_value = 0

print(f"\n{'='*70}")
print(f"  SUMMARY")
print(f"{'='*70}")
print(f"  Cash:               ${cash:.2f}")
print(f"  UWAM cost deployed: ${uwam_cost:.2f}")
print(f"  UWAM fees paid:     ${uwam_fees:.2f}")
print(f"  Total spent:        ${uwam_cost + uwam_fees:.2f}")
print(f"  Contracts held:     {uwam_contracts}")
print(f"  Max value (all NO): ${cash + max_value:.2f}")
print(f"  Min value (all YES):${cash + min_value:.2f}")
print(f"")
print(f"  Starting bankroll:  $969.54")
print(f"  Cash + cost back:   ${cash + uwam_cost:.2f} (cash if we cancel everything)")
print(f"")
print(f"  Mar 17 allocation:  ${date_counts.get('26MAR17', {}).get('cost', 0):.2f}")
print(f"  Target (5x 2%):    ${969.54 * 0.02 * 5:.2f} on starting bankroll")
print(f"{'='*70}")
