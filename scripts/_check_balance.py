"""Check Kalshi balance and open positions."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient

env = load_env(Path(__file__).resolve().parents[1] / ".env")
pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
env.update({k: v for k, v in pred_env.items() if k not in env})

client = KalshiClient.from_env(env, mode="trade")
bal = client.get_balance()
balance_cents = bal.get("balance", 0)
print(f"Cash available: ${balance_cents / 100:.2f}")

positions = client.get_positions()
pos_list = positions.get("market_positions", [])
open_pos = [p for p in pos_list if abs(p.get("position", 0)) > 0]
print(f"Open positions: {len(open_pos)}")
total_exposure = 0
for p in open_pos:
    ticker = p.get("ticker", "")
    qty = p.get("position", 0)
    side = "YES" if qty > 0 else "NO"
    print(f"  {ticker}: {abs(qty)} {side}")
    total_exposure += abs(qty)
print(f"Total contracts outstanding: {total_exposure}")
print(f"Estimated total equity: ~${balance_cents / 100:.2f} + unsettled positions")
