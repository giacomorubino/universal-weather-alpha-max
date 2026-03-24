#!/usr/bin/env python3
"""Check Mar 18 order status + crossing analysis."""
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

resp = client.get_orders()
orders = resp.get("orders", [])
mar18 = [o for o in orders if "26MAR18" in o.get("ticker", "")]

print(f"Mar 18 orders: {len(mar18)}")
print()

for o in mar18:
    t = o["ticker"]
    status = o["status"]
    init = int(float(o.get("initial_count_fp", 0)))
    filled = int(float(o.get("fill_count_fp", 0)))
    rest = int(float(o.get("remaining_count_fp", 0)))
    no_p = o.get("no_price_dollars", "")
    cost = float(o.get("taker_fill_cost_dollars", 0))
    maker_cost = float(o.get("maker_fill_cost_dollars", 0))

    if rest > 0:
        # Get orderbook for crossing analysis
        ob = client.get_orderbook(t, depth=3)
        ob_fp = ob.get("orderbook_fp", {})
        yes_levels = ob_fp.get("yes_dollars", [])
        no_levels = ob_fp.get("no_dollars", [])

        no_bid = float(no_levels[-1][0]) if no_levels else 0
        no_ask = (1.0 - float(yes_levels[-1][0])) if yes_levels else 1.0
        spread = int(round((no_ask - no_bid) * 100))

        # Edge at ask
        no_p_val = float(no_p) if no_p else 0
        cross_yes = 1.0 - no_ask
        if no_ask >= 0.90:
            hit = 0.97
        elif no_ask >= 0.80:
            hit = 0.90
        elif no_ask >= 0.70:
            hit = 0.80
        elif no_ask >= 0.60:
            hit = 0.68
        else:
            hit = 0.60
        edge = hit * cross_yes - (1 - hit) * no_ask

        action = f"CROSS @ ${no_ask:.2f} (edge=${edge:.3f})" if edge > 0 else f"NO EDGE at ask ${no_ask:.2f}"

        print(f"  {t:<34s} {status:<10s} fill={filled} rest={rest} "
              f"our=${no_p} bid=${no_bid:.2f} ask=${no_ask:.2f} spd={spread}c  {action}")
        time.sleep(0.05)
    else:
        print(f"  {t:<34s} {status:<10s} fill={filled} rest={rest} "
              f"cost=${cost + maker_cost:.2f}  DONE")

bal = client.get_balance()
print(f"\nBalance: ${bal.get('balance', 0) / 100:.2f}")
