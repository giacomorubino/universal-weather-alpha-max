#!/usr/bin/env python3
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uwam.config.env import load_env
from uwam.data.kalshi_client import KalshiClient

ROOT = Path(__file__).resolve().parents[1]
env = load_env(ROOT / ".env")
pred_env = load_env(Path("/mnt/c/Users/giaco/projects/predmarket/.env"))
env.update({k: v for k, v in pred_env.items() if k not in env})
client = KalshiClient.from_env(env, mode="trade")

resp = client.get_positions()
print("Top-level keys:", list(resp.keys()))
positions = resp.get("market_positions", [])
print(f"Positions: {len(positions)}")

if positions:
    print("\nFirst 3 positions (raw):")
    for p in positions[:3]:
        print(json.dumps(p, indent=2, default=str))
        print()

# Also check event_positions if present
ep = resp.get("event_positions", [])
if ep:
    print(f"\nEvent positions: {len(ep)}")
    print(json.dumps(ep[0], indent=2, default=str))

# Also try the portfolio balance endpoint for total value
print("\nBalance endpoint:")
print(json.dumps(client.get_balance(), indent=2, default=str))
