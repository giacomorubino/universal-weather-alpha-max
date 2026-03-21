"""Environment loading — API keys, paths, runtime mode."""
from __future__ import annotations

import os
from pathlib import Path


def load_env(env_path: Path | None = None) -> dict[str, str]:
    """Load .env file and return key-value pairs."""
    if env_path is None:
        # Search upward from cwd
        for candidate in [Path.cwd() / ".env", Path.cwd().parent / ".env"]:
            if candidate.exists():
                env_path = candidate
                break

    env = {}
    if env_path and env_path.exists():
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" in line:
                    key, _, val = line.partition("=")
                    env[key.strip()] = val.strip().strip('"').strip("'")

    # Also check OS env
    for key in ["KALSHI_API_KEY_ID", "KALSHI_PRIVATE_KEY_PATH",
                 "KALSHI_TRADING_KEY_PATH", "KALSHI_TRADING_KEY"]:
        if key in os.environ:
            env[key] = os.environ[key]

    return env
