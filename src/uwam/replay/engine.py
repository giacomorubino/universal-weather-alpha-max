"""Historical replay engine — reproduce frac_in V3 results inside UWAM.

Loads predmarket's real V3 ensemble + settled market data.
Runs the exact same scoring/selection/sizing pipeline as production.
Produces parity report against predmarket's original results.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from uwam.features.geometry import compute_geometry_features

logger = logging.getLogger(__name__)

PREDMARKET_DATA = Path("/mnt/c/Users/giaco/projects/predmarket/data/weather")

# Map from file-name cities to UWAM registry city names
CITY_FILE_MAP = {
    "NYC": "NYC_ensemble.parquet",
    "Denver": "Denver_ensemble.parquet",
    "Chicago": "Chicago_ensemble.parquet",
    "Austin": "Austin_ensemble.parquet",
    "Washington": "Washington_ensemble.parquet",
    "Houston": "Houston_ensemble.parquet",
    "San Francisco": "San Francisco_ensemble.parquet",
    "Philadelphia": "Philadelphia_ensemble.parquet",
    "Phoenix": "Phoenix_ensemble.parquet",
    "Las Vegas": "Las Vegas_ensemble.parquet",
    "Dallas": "Dallas_ensemble.parquet",
    "Boston": "Boston_ensemble.parquet",
    "Minneapolis": "Minneapolis_ensemble.parquet",
    "Seattle": "Seattle_ensemble.parquet",
    "Miami": "Miami_ensemble.parquet",
    "Los Angeles": "Los Angeles_ensemble.parquet",
    "Atlanta": "Atlanta_ensemble.parquet",
    "Portland": "Portland_ensemble.parquet",
    "Detroit": "Detroit_ensemble.parquet",
}


@dataclass
class ReplayTrade:
    """One replay trade."""
    date: date
    ticker: str
    city: str
    market_type: str
    midpoint: float
    threshold_low: float
    threshold_high: float
    frac_in: float
    score: float
    yes_price: float
    no_price: float
    settlement: float       # 0.0 = NO wins, 1.0 = YES wins
    n_contracts: int
    cost: float             # n * no_price
    fee: float
    pnl: float              # realized PnL after fees
    rank: int


@dataclass
class ReplayResult:
    """Complete replay result."""
    trades: list[ReplayTrade] = field(default_factory=list)
    strategy: str = ""
    n_dates: int = 0
    bankroll: float = 1000.0
    equity_curve: list[float] = field(default_factory=list)

    @property
    def n_trades(self) -> int:
        return len(self.trades)

    @property
    def total_pnl(self) -> float:
        return sum(t.pnl for t in self.trades)

    @property
    def hit_rate(self) -> float:
        if not self.trades:
            return 0.0
        return sum(1 for t in self.trades if t.pnl > 0) / len(self.trades)

    @property
    def avg_win(self) -> float:
        wins = [t.pnl for t in self.trades if t.pnl > 0]
        return np.mean(wins) if wins else 0.0

    @property
    def avg_loss(self) -> float:
        losses = [t.pnl for t in self.trades if t.pnl <= 0]
        return np.mean(losses) if losses else 0.0

    @property
    def sharpe(self) -> float:
        if not self.trades:
            return 0.0
        daily_pnl = {}
        for t in self.trades:
            d = t.date
            daily_pnl[d] = daily_pnl.get(d, 0.0) + t.pnl
        pnls = list(daily_pnl.values())
        if len(pnls) < 2 or np.std(pnls) == 0:
            return 0.0
        return np.mean(pnls) / np.std(pnls) * np.sqrt(252)

    @property
    def max_drawdown_pct(self) -> float:
        if not self.equity_curve:
            return 0.0
        peak = self.equity_curve[0]
        max_dd = 0.0
        for eq in self.equity_curve:
            peak = max(peak, eq)
            dd = (peak - eq) / peak if peak > 0 else 0.0
            max_dd = max(max_dd, dd)
        return max_dd * 100

    def city_breakdown(self) -> dict[str, dict]:
        cities = {}
        for t in self.trades:
            if t.city not in cities:
                cities[t.city] = {"trades": 0, "pnl": 0.0, "wins": 0}
            cities[t.city]["trades"] += 1
            cities[t.city]["pnl"] += t.pnl
            if t.pnl > 0:
                cities[t.city]["wins"] += 1
        for c in cities:
            cities[c]["hit_rate"] = cities[c]["wins"] / cities[c]["trades"] if cities[c]["trades"] > 0 else 0
        return dict(sorted(cities.items(), key=lambda x: x[1]["pnl"], reverse=True))

    def bucket_breakdown(self) -> dict[str, dict]:
        """Break down by YES price bucket."""
        buckets = {}
        for t in self.trades:
            if t.yes_price < 0.15:
                b = "<15c"
            elif t.yes_price < 0.30:
                b = "15-30c"
            elif t.yes_price < 0.50:
                b = "30-50c"
            elif t.yes_price < 0.70:
                b = "50-70c"
            else:
                b = "70c+"
            if b not in buckets:
                buckets[b] = {"trades": 0, "pnl": 0.0, "wins": 0}
            buckets[b]["trades"] += 1
            buckets[b]["pnl"] += t.pnl
            if t.pnl > 0:
                buckets[b]["wins"] += 1
        for b in buckets:
            buckets[b]["hit_rate"] = buckets[b]["wins"] / buckets[b]["trades"] if buckets[b]["trades"] > 0 else 0
        return buckets


def _kalshi_fee(n: int, yes_price_cents: int, rate: float = 0.07) -> float:
    p = yes_price_cents / 100.0
    raw = rate * n * p * (1 - p)
    return math.ceil(raw * 100) / 100


def load_ensemble_data(
    cities: list[str] | None = None,
    data_dir: Path = PREDMARKET_DATA / "ensemble_forecasts_real_v3",
) -> dict[str, pd.DataFrame]:
    """Load V3 interpolated ensemble data for each city.

    Data provenance:
        Uses REAL 51-member ECMWF IFS025 ensemble fetched from Open-Meteo's
        ensemble API. These are genuine perturbed initial-condition members,
        NOT pseudo-ensemble approximations. See strict_engine.py docstring
        for full provenance details and the predmarket Chicago incident
        context for why this distinction matters.
    """
    result = {}
    target_cities = cities or list(CITY_FILE_MAP.keys())
    for city in target_cities:
        fname = CITY_FILE_MAP.get(city)
        if not fname:
            continue
        path = data_dir / fname
        if not path.exists():
            logger.warning("No ensemble data for %s at %s", city, path)
            continue
        df = pd.read_parquet(path)
        df["date"] = pd.to_datetime(df["date"]).dt.date
        result[city] = df
    logger.info("Loaded ensemble data for %d cities", len(result))
    return result


def load_settled_markets(
    path: Path = PREDMARKET_DATA / "kalshi_markets" / "settled_markets.parquet",
) -> pd.DataFrame:
    """Load settled market data."""
    df = pd.read_parquet(path)
    df["event_date"] = pd.to_datetime(df["event_date"]).dt.date
    # Normalize city names to match ensemble data
    city_remap = {"Washington DC": "Washington"}
    df["city"] = df["city"].replace(city_remap)
    logger.info("Loaded %d settled markets", len(df))
    return df


def run_replay(
    ensemble_data: dict[str, pd.DataFrame],
    markets: pd.DataFrame,
    strategy: str = "frac_in",
    top_k: int = 10,
    bankroll: float = 1000.0,
    sizing_mode: str = "proportional",
    allocation_pct: float = 2.5,
    fixed_notional: float = 25.0,
    fee_rate: float = 0.07,
    slippage_bp: float = 1.0,
    min_yes_price: float = 0.03,
    max_yes_price: float = 0.90,
    contract_types: list[str] | None = None,
    city_whitelist: list[str] | None = None,
    city_blacklist: list[str] | None = None,
    min_trades: int = 2,
) -> ReplayResult:
    """Run the full historical replay.

    For each date:
      1. Get all settled contracts for that date
      2. Filter by universe rules
      3. Compute frac_in from ensemble
      4. Select top-k
      5. Size and compute PnL
    """
    contract_types = contract_types or ["B"]
    city_blacklist = city_blacklist or []

    # Get all unique dates that have both ensemble and market data
    all_dates = set()
    for city, edf in ensemble_data.items():
        all_dates.update(edf["date"].unique())
    market_dates = set(markets["event_date"].unique())
    valid_dates = sorted(all_dates & market_dates)

    logger.info("Replay: %d valid dates, %s strategy", len(valid_dates), strategy)

    result = ReplayResult(strategy=strategy, bankroll=bankroll)
    equity = bankroll

    member_cols = [f"member_{i}" for i in range(51)]

    for d in valid_dates:
        # Get markets for this date
        day_markets = markets[markets["event_date"] == d].copy()

        # Filter by contract type, price, and liquidity
        day_markets = day_markets[day_markets["market_type"].isin(contract_types)]
        day_markets = day_markets[day_markets["snapshot_yes_price"].between(min_yes_price, max_yes_price)]
        if min_trades > 0:
            day_markets = day_markets[day_markets["n_trades_before_7pm"] >= min_trades]

        if day_markets.empty:
            result.equity_curve.append(equity)
            continue

        # Score each contract
        scored = []
        for _, row in day_markets.iterrows():
            city = row["city"]
            if city in city_blacklist:
                continue
            if city_whitelist and city not in city_whitelist:
                continue
            if city not in ensemble_data:
                continue

            edf = ensemble_data[city]
            day_ens = edf[edf["date"] == d]
            if day_ens.empty:
                continue

            # Extract member values
            available_cols = [c for c in member_cols if c in day_ens.columns]
            members = day_ens[available_cols].values.flatten().astype(float)
            valid = members[np.isfinite(members)]
            if len(valid) < 30:
                continue

            # Compute geometry
            features = compute_geometry_features(
                members,
                row["threshold_low"],
                row["threshold_high"],
                row["market_type"],
                is_lower_tail=False,
            )
            if features is None:
                continue

            if strategy == "frac_in":
                score = features.frac_in
            elif strategy == "random":
                score = np.random.random()
            else:
                score = features.frac_in

            yes_price = row["snapshot_yes_price"]
            scored.append({
                "ticker": row["ticker"],
                "city": city,
                "market_type": row["market_type"],
                "midpoint": row["midpoint"],
                "threshold_low": row["threshold_low"],
                "threshold_high": row["threshold_high"],
                "frac_in": features.frac_in,
                "score": score,
                "yes_price": yes_price,
                "no_price": 1.0 - yes_price,
                "settlement": row["settlement"],
            })

        if not scored:
            result.equity_curve.append(equity)
            continue

        # Rank and select top-k
        scored.sort(key=lambda x: x["score"], reverse=True)
        selected = scored[:top_k]

        # Size and compute PnL
        for rank, s in enumerate(selected):
            no_price = s["no_price"]
            yes_price_val = s["yes_price"]
            if no_price <= 0.01 or no_price >= 0.99:
                continue

            if sizing_mode == "proportional":
                alloc = equity * (allocation_pct / 100.0)
            else:
                alloc = fixed_notional

            alloc = min(alloc, 200.0)  # per-trade hard cap
            n_contracts = int(alloc / no_price)
            if n_contracts <= 0:
                continue

            # Fee
            yes_cents = int(round(s["yes_price"] * 100))
            fee = _kalshi_fee(n_contracts, yes_cents, fee_rate)

            # Slippage (1bp of notional)
            cost = n_contracts * no_price
            slippage = cost * slippage_bp / 10000.0

            # PnL: if settlement=0 (NO wins): profit = n * yes_price - fee - slippage
            #       if settlement=1 (YES wins): loss = -n * no_price - fee - slippage
            if s["settlement"] == 0.0:
                pnl = n_contracts * s["yes_price"] - fee - slippage
            else:
                pnl = -cost - fee - slippage

            equity += pnl
            pass  # no daily cap

            result.trades.append(ReplayTrade(
                date=d,
                ticker=s["ticker"],
                city=s["city"],
                market_type=s["market_type"],
                midpoint=s["midpoint"],
                threshold_low=s["threshold_low"],
                threshold_high=s["threshold_high"],
                frac_in=s["frac_in"],
                score=s["score"],
                yes_price=s["yes_price"],
                no_price=s["no_price"],
                settlement=s["settlement"],
                n_contracts=n_contracts,
                cost=cost,
                fee=fee,
                pnl=pnl,
                rank=rank,
            ))

        result.equity_curve.append(equity)

    result.n_dates = len(valid_dates)
    return result
