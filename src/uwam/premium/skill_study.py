"""Phase 4.5A — Deterministic forecast skill study.

Computes per-model forecast accuracy metrics against observed Tmax.
Currently runs on ECMWF historical data (707 dates × 19 cities).
Multi-model comparison will run once GFS/ICON/GEM archive accumulates.

Metrics computed:
  - MAE, RMSE, bias, median AE
  - P90, P95, P99 absolute error percentiles
  - Stratified by city, season, month
  - Pairwise model comparisons (Diebold-Mariano when >1 model available)

Phase 4.5B — Geometry explanatory power:
  - Per-model frac_in vs settlement
  - Rank IC (information coefficient)
  - Hit rate at various thresholds
  - Walk-forward replay performance
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from uwam.features.geometry import compute_geometry_features
from uwam.contracts.semantics import kalshi_entry_fee

logger = logging.getLogger(__name__)

# ── Data paths ──
PREDMARKET_DATA = Path("/mnt/c/Users/giaco/projects/predmarket/data/weather")
ENSEMBLE_DIR = PREDMARKET_DATA / "ensemble_forecasts_real_v3"
MARKETS_PATH = PREDMARKET_DATA / "kalshi_markets" / "settled_markets.parquet"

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
}

SEASON_MAP = {
    1: "winter", 2: "winter", 3: "spring",
    4: "spring", 5: "spring", 6: "summer",
    7: "summer", 8: "summer", 9: "fall",
    10: "fall", 11: "fall", 12: "winter",
}


# ═══════════════════════════════════════════════════════════════════
#  DATA LOADING
# ═══════════════════════════════════════════════════════════════════

def load_ensemble_and_obs(
    cities: list[str] | None = None,
    use_raw: bool = True,
) -> pd.DataFrame:
    """Load ECMWF ensemble members and observed Tmax.

    Args:
        cities: Subset of cities. None = all.
        use_raw: If True, use raw_member_* columns (pre-dressing).
                 If False, use member_* (dressing-transformed).

    Returns:
        DataFrame with columns:
            city, date, observed_tmax,
            member_0..member_50 (51 members),
            ens_mean, ens_std
    """
    if cities is None:
        cities = list(CITY_FILE_MAP.keys())

    frames = []
    for city in cities:
        fname = CITY_FILE_MAP.get(city)
        if fname is None:
            continue
        path = ENSEMBLE_DIR / fname
        if not path.exists():
            logger.warning("Missing ensemble file: %s", path)
            continue

        df = pd.read_parquet(path)
        df["city"] = city

        # Select member columns
        if use_raw:
            member_cols = [f"raw_member_{i}" for i in range(51)]
            if member_cols[0] not in df.columns:
                member_cols = [f"member_{i}" for i in range(51)]
        else:
            member_cols = [f"member_{i}" for i in range(51)]

        available = [c for c in member_cols if c in df.columns]
        if len(available) < 30:
            logger.warning("%s: only %d member columns", city, len(available))
            continue

        # Rename to standard member_0..member_N
        rename = {old: f"m{i}" for i, old in enumerate(available)}
        df = df.rename(columns=rename)

        # Compute ensemble stats
        m_cols = [f"m{i}" for i in range(len(available))]
        member_arr = df[m_cols].values
        df["ens_mean"] = np.nanmean(member_arr, axis=1)
        df["ens_std"] = np.nanstd(member_arr, axis=1)
        df["n_valid"] = np.sum(np.isfinite(member_arr), axis=1)

        keep = ["city", "date", "observed_tmax", "ens_mean", "ens_std", "n_valid"] + m_cols
        frames.append(df[keep].copy())

    if not frames:
        return pd.DataFrame()

    result = pd.concat(frames, ignore_index=True)
    result["date"] = pd.to_datetime(result["date"])
    result["month"] = result["date"].dt.month
    result["season"] = result["month"].map(SEASON_MAP)
    return result


def load_settled_markets() -> pd.DataFrame:
    """Load settled markets with settlement outcomes."""
    if not MARKETS_PATH.exists():
        logger.error("Markets file not found: %s", MARKETS_PATH)
        return pd.DataFrame()

    df = pd.read_parquet(MARKETS_PATH)
    df["event_date"] = pd.to_datetime(df["event_date"])

    # City name normalization
    city_remap = {"Washington DC": "Washington"}
    df["city"] = df["city"].replace(city_remap)

    return df


# ═══════════════════════════════════════════════════════════════════
#  4.5A: FORECAST SKILL METRICS
# ═══════════════════════════════════════════════════════════════════

@dataclass
class SkillMetrics:
    """Forecast skill metrics for one model-city-segment."""
    model: str
    city: str
    segment: str  # "all", season name, month, etc.
    n: int
    mae: float
    rmse: float
    bias: float  # mean(forecast - observed), positive = warm bias
    median_ae: float
    p90_ae: float
    p95_ae: float
    p99_ae: float
    std_error: float

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "city": self.city,
            "segment": self.segment,
            "n": self.n,
            "mae": round(self.mae, 3),
            "rmse": round(self.rmse, 3),
            "bias": round(self.bias, 3),
            "median_ae": round(self.median_ae, 3),
            "p90_ae": round(self.p90_ae, 3),
            "p95_ae": round(self.p95_ae, 3),
            "p99_ae": round(self.p99_ae, 3),
            "std_error": round(self.std_error, 3),
        }


def compute_skill(
    forecast: np.ndarray,
    observed: np.ndarray,
    model: str,
    city: str,
    segment: str,
) -> SkillMetrics | None:
    """Compute forecast skill metrics."""
    mask = np.isfinite(forecast) & np.isfinite(observed)
    f = forecast[mask]
    o = observed[mask]
    n = len(f)
    if n < 10:
        return None

    errors = f - o
    abs_errors = np.abs(errors)

    return SkillMetrics(
        model=model,
        city=city,
        segment=segment,
        n=n,
        mae=float(np.mean(abs_errors)),
        rmse=float(np.sqrt(np.mean(errors ** 2))),
        bias=float(np.mean(errors)),
        median_ae=float(np.median(abs_errors)),
        p90_ae=float(np.percentile(abs_errors, 90)),
        p95_ae=float(np.percentile(abs_errors, 95)),
        p99_ae=float(np.percentile(abs_errors, 99)),
        std_error=float(np.std(errors)),
    )


def run_skill_study(
    data: pd.DataFrame,
    model_name: str = "ecmwf_ifs025",
) -> list[SkillMetrics]:
    """Run full skill study for one model.

    Returns list of SkillMetrics for each city × segment combination.
    """
    results = []

    # Global
    m = compute_skill(
        data["ens_mean"].values, data["observed_tmax"].values,
        model_name, "ALL", "all",
    )
    if m:
        results.append(m)

    # By city
    for city in sorted(data["city"].unique()):
        subset = data[data["city"] == city]
        m = compute_skill(
            subset["ens_mean"].values, subset["observed_tmax"].values,
            model_name, city, "all",
        )
        if m:
            results.append(m)

        # By season
        for season in ["spring", "summer", "fall", "winter"]:
            ss = subset[subset["season"] == season]
            m = compute_skill(
                ss["ens_mean"].values, ss["observed_tmax"].values,
                model_name, city, season,
            )
            if m:
                results.append(m)

    # By season (global)
    for season in ["spring", "summer", "fall", "winter"]:
        ss = data[data["season"] == season]
        m = compute_skill(
            ss["ens_mean"].values, ss["observed_tmax"].values,
            model_name, "ALL", season,
        )
        if m:
            results.append(m)

    return results


# ═══════════════════════════════════════════════════════════════════
#  4.5B: GEOMETRY EXPLANATORY POWER
# ═══════════════════════════════════════════════════════════════════

@dataclass
class GeometryAlphaResult:
    """Per-model geometry feature explanatory power for one city."""
    model: str
    city: str
    segment: str
    n_contracts: int

    # frac_in vs settlement
    frac_in_rank_ic: float       # rank IC (Spearman corr of frac_in vs -settlement)
    frac_in_hit_rate_055: float  # NO hit rate when frac_in >= 0.55
    frac_in_hit_rate_050: float
    frac_in_hit_rate_040: float
    n_above_055: int
    n_above_050: int
    n_above_040: int

    # EV per trade at threshold
    ev_per_trade_055: float      # avg NO PnL when frac_in >= 0.55
    ev_per_trade_050: float
    ev_per_trade_040: float

    # Settlement rate
    overall_yes_rate: float      # P(YES) in universe

    def to_dict(self) -> dict:
        def _f(v):
            return round(float(v), 4) if isinstance(v, float) and np.isfinite(v) else v
        return {k: _f(v) if isinstance(v, float) else v
                for k, v in self.__dict__.items()}


def compute_geometry_alpha(
    ensemble_data: pd.DataFrame,
    markets: pd.DataFrame,
    model_name: str = "ecmwf_ifs025",
    city: str = "ALL",
    segment: str = "all",
    fee_rate: float = 0.07,
) -> GeometryAlphaResult | None:
    """Compute geometry feature explanatory power.

    Joins ensemble members with settled contracts, computes frac_in
    per contract, then evaluates against settlement outcomes.
    """
    # Filter markets to B-contracts with overlapping dates
    mkt = markets[markets["market_type"] == "B"].copy()
    if city != "ALL":
        mkt = mkt[mkt["city"] == city]

    ens = ensemble_data.copy()
    if city != "ALL":
        ens = ens[ens["city"] == city]

    # Join on (city, date)
    ens["join_date"] = ens["date"].dt.date
    mkt["join_date"] = mkt["event_date"].dt.date

    # Get member columns
    m_cols = [c for c in ens.columns if c.startswith("m") and c[1:].isdigit()]
    ens_slim = ens[["city", "join_date"] + m_cols].drop_duplicates(subset=["city", "join_date"])

    merged = mkt.merge(ens_slim, on=["city", "join_date"], how="inner")

    if len(merged) < 20:
        return None

    # Compute frac_in for each contract
    frac_ins = []
    for _, row in merged.iterrows():
        members = np.array([row[c] for c in m_cols], dtype=float)
        features = compute_geometry_features(
            members, row["threshold_low"], row["threshold_high"],
            row["market_type"], is_lower_tail=False,
        )
        frac_ins.append(features.frac_in if features else np.nan)

    merged["frac_in"] = frac_ins
    merged = merged.dropna(subset=["frac_in", "settlement", "snapshot_yes_price"])

    if len(merged) < 20:
        return None

    n = len(merged)
    fi = merged["frac_in"].values
    settled_yes = merged["settlement"].values  # 1.0 = YES, 0.0 = NO
    yes_prices = merged["snapshot_yes_price"].values

    # Rank IC: Spearman correlation of frac_in with -settlement
    # Higher frac_in should predict NO (settlement=0), so we expect negative correlation
    from scipy.stats import spearmanr
    ic, _ = spearmanr(fi, settled_yes)

    # Hit rates and EV at thresholds
    def _hit_ev(threshold):
        mask = fi >= threshold
        n_above = int(np.sum(mask))
        if n_above == 0:
            return 0.0, n_above, 0.0
        # NO hit rate = fraction where settlement == 0
        hits = np.mean(settled_yes[mask] == 0.0)
        # Simple EV: win $1-no_price when NO wins, lose no_price when YES wins
        # Approximate with YES price as cost proxy
        no_prices = 1.0 - yes_prices[mask]
        pnl_per = np.where(
            settled_yes[mask] == 0.0,
            1.0 - no_prices,  # win: $1 - cost
            -no_prices,       # lose: -cost
        )
        # Subtract approximate fees
        fees = np.array([
            kalshi_entry_fee(1, int(round(yp * 100)), fee_rate)
            for yp in yes_prices[mask]
        ])
        ev = float(np.mean(pnl_per - fees))
        return float(hits), n_above, ev

    hr_055, n_055, ev_055 = _hit_ev(0.55)
    hr_050, n_050, ev_050 = _hit_ev(0.50)
    hr_040, n_040, ev_040 = _hit_ev(0.40)

    return GeometryAlphaResult(
        model=model_name,
        city=city,
        segment=segment,
        n_contracts=n,
        frac_in_rank_ic=float(ic),
        frac_in_hit_rate_055=hr_055,
        frac_in_hit_rate_050=hr_050,
        frac_in_hit_rate_040=hr_040,
        n_above_055=n_055,
        n_above_050=n_050,
        n_above_040=n_040,
        ev_per_trade_055=ev_055,
        ev_per_trade_050=ev_050,
        ev_per_trade_040=ev_040,
        overall_yes_rate=float(np.mean(settled_yes)),
    )
