"""Strict replay engine — statistically honest historical backtest.

Key differences from legacy engine.py:
  1. Uses NWS-aligned frac_in (2°F window via corrected geometry.py)
  2. Uses canonical contract semantics for settlement verification
  3. Uses canonical metrics (all calendar days, pct returns, ddof=1, sqrt(365))
  4. Supports multiple replay modes (optimistic/base/strict/conservative)
  5. Fixed notional sizing (matches live; no Kelly with full-sample hit rates)
  6. No city blacklist (removed data-mined filter)
  7. Explicit fill price assumptions per mode
  8. Settlement verified independently via contract semantics engine
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from uwam.contracts.semantics import (
    ContractSemantics,
    parse_contract_semantics,
    settles_yes,
    kalshi_entry_fee,
    no_pnl_per_contract,
    round_half_up,
)
from uwam.config.remediated import RemediatedConfig, ReplayAssumptions, ReplayMode
from uwam.features.geometry import compute_geometry_features
from uwam.metrics.core import compute_metrics_summary, MetricsSummary

logger = logging.getLogger(__name__)

PREDMARKET_DATA = Path("/mnt/c/Users/giaco/projects/predmarket/data/weather")
# Windows fallback
if not PREDMARKET_DATA.exists():
    PREDMARKET_DATA = Path("C:/Users/giaco/projects/predmarket/data/weather")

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
class StrictReplayTrade:
    """One replay trade with full provenance."""
    date: date
    ticker: str
    city: str
    market_type: str
    midpoint: float
    threshold_low: float
    threshold_high: float
    frac_in: float
    score: float
    yes_price: float         # snapshot YES price
    no_price: float          # 1 - yes_price
    fill_price: float        # actual assumed fill price (depends on replay mode)
    settlement: float        # 0.0 or 1.0 (from market data)
    settlement_verified: bool  # True if independently verified via semantics engine
    n_contracts: int
    cost: float
    fee: float
    slippage: float
    pnl: float
    rank: int
    replay_mode: str


@dataclass
class StrictReplayResult:
    """Complete strict replay result with canonical metrics."""
    trades: list[StrictReplayTrade] = field(default_factory=list)
    strategy: str = ""
    config: RemediatedConfig | None = None
    assumptions: ReplayAssumptions | None = None
    n_dates: int = 0
    bankroll: float = 1000.0
    metrics: MetricsSummary | None = None
    settlement_mismatches: int = 0

    @property
    def n_trades(self) -> int:
        return len(self.trades)

    def compute_metrics(self) -> MetricsSummary:
        """Compute canonical metrics from trades."""
        if not self.trades:
            return compute_metrics_summary([], [], self.bankroll)
        trade_dates = [t.date for t in self.trades]
        trade_pnls = [t.pnl for t in self.trades]
        self.metrics = compute_metrics_summary(
            trade_dates, trade_pnls, self.bankroll
        )
        return self.metrics

    def city_breakdown(self) -> dict[str, dict]:
        cities: dict[str, dict] = {}
        for t in self.trades:
            if t.city not in cities:
                cities[t.city] = {"trades": 0, "pnl": 0.0, "wins": 0}
            cities[t.city]["trades"] += 1
            cities[t.city]["pnl"] += t.pnl
            if t.pnl > 0:
                cities[t.city]["wins"] += 1
        for c in cities:
            n = cities[c]["trades"]
            cities[c]["hit_rate"] = cities[c]["wins"] / n if n > 0 else 0
        return dict(sorted(cities.items(), key=lambda x: x[1]["pnl"], reverse=True))

    def bucket_breakdown(self) -> dict[str, dict]:
        buckets: dict[str, dict] = {}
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
            n = buckets[b]["trades"]
            buckets[b]["hit_rate"] = buckets[b]["wins"] / n if n > 0 else 0
        return buckets


def load_ensemble_data(
    cities: list[str] | None = None,
    data_dir: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Load V3 interpolated ensemble data for each city.

    Data provenance:
        Uses REAL 51-member ECMWF IFS025 ensemble fetched from Open-Meteo's
        ensemble API (https://ensemble-api.open-meteo.com/v1/ensemble).
        These are NOT pseudo-ensemble members (e.g., perturbed deterministic
        forecasts or lagged-average ensembles). Each parquet file contains
        columns member_0 through member_50, representing the 51 perturbed
        initial-condition members of the ECMWF IFS025 system.

        V3 extraction applies per-member quadratic interpolation to recover
        sub-hourly Tmax peaks within the settlement window (LST midnight-to-
        midnight), with guardrails (max uplift 2°F or 0.75× local amplitude).

        Context: The predmarket Chicago incident (Mar 9, 2026) demonstrated
        that ECMWF model busts do occur — the IFS025 forecast 65.3°F vs
        actual 73-74°F. Ensemble provenance must be documented so downstream
        users know whether underdispersion statistics are computed from real
        ensemble spread or from a pseudo-ensemble approximation.
    """
    if data_dir is None:
        data_dir = PREDMARKET_DATA / "ensemble_forecasts_real_v3"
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
    path: Path | None = None,
) -> pd.DataFrame:
    """Load settled market data.

    Snapshot timing:
        The ``snapshot_yes_price`` column captures the YES mid-market price
        from Kalshi's orderbook at the time of data collection, which occurs
        before the 12z ECMWF ensemble forecast arrives (~5:50 PM ET). The
        daemon trades AFTER the ensemble arrives, when prices may have
        partially adjusted. This timing mismatch means replay overstates
        the edge available at execution time.

        The ``n_trades_before_7pm`` column counts trades that occurred before
        7 PM ET on the event date, serving as a liquidity/quoting filter.
        Higher values indicate the contract had genuine two-sided activity
        before the ensemble-driven signal window.
    """
    if path is None:
        path = PREDMARKET_DATA / "kalshi_markets" / "settled_markets.parquet"
    df = pd.read_parquet(path)
    df["event_date"] = pd.to_datetime(df["event_date"]).dt.date
    city_remap = {"Washington DC": "Washington"}
    df["city"] = df["city"].replace(city_remap)
    logger.info("Loaded %d settled markets", len(df))
    return df


def _compute_fill_price(
    yes_price: float,
    assumptions: ReplayAssumptions,
) -> float:
    """Compute the assumed NO fill price based on replay mode.

    For NO-side:
      midpoint: no_price = 1 - yes_price
      ask_side: no_price = 1 - yes_price + spread_estimate (we add 1c as proxy)
      ask_plus_slippage: no_price = 1 - yes_price + spread_estimate + slippage
    """
    no_mid = 1.0 - yes_price
    slippage = assumptions.slippage_cents / 100.0

    if assumptions.fill_price_rule == "midpoint":
        return no_mid
    elif assumptions.fill_price_rule == "ask_side":
        # Approximate: NO ask ≈ midpoint + 0.5 * typical spread (1c)
        return min(no_mid + 0.005, 0.99)
    else:  # ask_plus_slippage
        return min(no_mid + 0.005 + slippage, 0.99)


def run_strict_replay(
    ensemble_data: dict[str, pd.DataFrame],
    markets: pd.DataFrame,
    config: RemediatedConfig | None = None,
    assumptions: ReplayAssumptions | None = None,
    strategy: str = "frac_in",
) -> StrictReplayResult:
    """Run strict historical replay with honest assumptions.

    For each date:
      1. Get all settled contracts for that date
      2. Filter by universe rules (NO blacklist, quoted, price bounds)
      3. Compute NWS-aligned frac_in from ensemble
      4. Select top-k
      5. Size with fixed notional (NOT Kelly)
      6. Verify settlement independently
      7. Compute PnL with explicit fee and slippage
    """
    if config is None:
        config = RemediatedConfig()
    if assumptions is None:
        assumptions = ReplayAssumptions.base()

    contract_types = config.contract_types or ["B"]
    city_blacklist = config.city_blacklist or []

    # Get valid dates
    all_dates = set()
    for city, edf in ensemble_data.items():
        all_dates.update(edf["date"].unique())
    market_dates = set(markets["event_date"].unique())
    valid_dates = sorted(all_dates & market_dates)

    logger.info("Strict replay: %d dates, %s mode, %s strategy",
                len(valid_dates), assumptions.mode.value, strategy)

    result = StrictReplayResult(
        strategy=strategy,
        config=config,
        assumptions=assumptions,
        bankroll=config.bankroll,
    )
    equity = config.bankroll
    member_cols = [f"member_{i}" for i in range(51)]

    for d in valid_dates:
        day_markets = markets[markets["event_date"] == d].copy()
        day_markets = day_markets[day_markets["market_type"].isin(contract_types)]
        day_markets = day_markets[
            day_markets["snapshot_yes_price"].between(config.min_yes_price, config.max_yes_price)
        ]
        if assumptions.min_trades_before_snapshot > 0:
            day_markets = day_markets[
                day_markets["n_trades_before_7pm"] >= assumptions.min_trades_before_snapshot
            ]

        if day_markets.empty:
            continue

        scored = []
        for _, row in day_markets.iterrows():
            city = row["city"]
            if city in city_blacklist:
                continue
            if config.city_whitelist and city not in config.city_whitelist:
                continue
            if city not in ensemble_data:
                continue

            edf = ensemble_data[city]
            day_ens = edf[edf["date"] == d]
            if day_ens.empty:
                continue

            available_cols = [c for c in member_cols if c in day_ens.columns]
            members = day_ens[available_cols].values.flatten().astype(float)
            valid_members = members[np.isfinite(members)]
            if len(valid_members) < config.min_valid_members:
                continue

            # NWS-aligned geometry features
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

            # Verify settlement independently using contract semantics
            settlement_from_data = row["settlement"]
            settlement_verified = False
            if "obs_high" in row.index and pd.notna(row.get("obs_high")):
                obs_high_int = round_half_up(row["obs_high"])
                sem = parse_contract_semantics(
                    row["ticker"],
                    is_lower_tail=(row.get("is_lower_tail", False) if row["market_type"] == "T" else None),
                )
                if sem is not None:
                    expected_yes = settles_yes(sem, obs_high_int)
                    expected_settlement = 1.0 if expected_yes else 0.0
                    settlement_verified = abs(expected_settlement - settlement_from_data) < 0.01
                    if not settlement_verified:
                        result.settlement_mismatches += 1
                        logger.warning(
                            "Settlement mismatch: %s obs=%s expected=%.0f got=%.0f",
                            row["ticker"], obs_high_int, expected_settlement, settlement_from_data,
                        )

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
                "settlement": settlement_from_data,
                "settlement_verified": settlement_verified,
            })

        if not scored:
            continue

        # Rank and select top-k
        scored.sort(key=lambda x: x["score"], reverse=True)
        selected = scored[:config.top_k]

        # Size and compute PnL
        for rank, s in enumerate(selected):
            yes_price_val = s["yes_price"]
            no_price_mid = s["no_price"]

            # Fill price depends on replay mode
            fill_price = _compute_fill_price(yes_price_val, assumptions)

            if fill_price <= 0.01 or fill_price >= 0.99:
                continue

            # Fixed notional sizing
            alloc = min(config.fixed_notional, config.max_position_per_trade)
            n_contracts = int(alloc / fill_price)
            n_contracts = min(n_contracts, assumptions.max_contracts_per_order)
            if n_contracts <= 0:
                continue

            # Fee
            yes_cents = int(round(yes_price_val * 100))
            fee = kalshi_entry_fee(n_contracts, yes_cents, config.kalshi_fee_rate)

            # Slippage (already embedded in fill_price for ask_side modes)
            cost = n_contracts * fill_price
            slippage_cost = 0.0  # slippage already in fill_price

            # PnL using canonical formula
            fee_per_contract = fee / n_contracts if n_contracts > 0 else 0.0
            settlement_yes = s["settlement"] == 1.0
            pnl_per = no_pnl_per_contract(settlement_yes, fill_price, fee_per_contract)
            pnl = pnl_per * n_contracts

            equity += pnl

            result.trades.append(StrictReplayTrade(
                date=d,
                ticker=s["ticker"],
                city=s["city"],
                market_type=s["market_type"],
                midpoint=s["midpoint"],
                threshold_low=s["threshold_low"],
                threshold_high=s["threshold_high"],
                frac_in=s["frac_in"],
                score=s["score"],
                yes_price=yes_price_val,
                no_price=no_price_mid,
                fill_price=fill_price,
                settlement=s["settlement"],
                settlement_verified=s["settlement_verified"],
                n_contracts=n_contracts,
                cost=cost,
                fee=fee,
                slippage=slippage_cost,
                pnl=pnl,
                rank=rank,
                replay_mode=assumptions.mode.value,
            ))

    result.n_dates = len(valid_dates)
    result.compute_metrics()
    return result
