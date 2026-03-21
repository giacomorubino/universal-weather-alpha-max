"""Single signal cycle — discover, score, filter, size, execute.

Implements the daemon's trading logic:
  1. Connect to Kalshi (trade or read-only mode)
  2. Check balance, get existing positions
  3. Discover B-only bracket contracts with YES < 30c
  4. Fetch ECMWF 51-member ensemble per city
  5. Compute NWS-aligned frac_in, filter >= 0.50
  6. Kelly-size by frac_in tier (quarter-Kelly)
  7. Execute through safety layer, log everything

Why frac_in works (post-underdispersion analysis):
  The ECMWF ensemble is dramatically miscalibrated for Kalshi 2°F brackets.
  frac_in is NOT a probability — it is an overconfidence/concentration
  indicator. The actual P(YES settles) is nearly flat at ~8-15% across the
  YES < 30c universe regardless of frac_in, while the ensemble implies
  50-100%. The daemon exploits this systematic gap:
    - Underdispersion: ensemble spread (~0.5-1.0°F) << real error (~2-4°F)
    - Narrow brackets: 2°F geometry amplifies underdispersion
    - Market prices embed ensemble-derived overconfidence

Signal filter (from backtest): frac_in >= 0.50 AND YES < 30c
  → 92% NO hit rate (in-sample; OOS validated via walk-forward)
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from uwam.config.env import load_env
from uwam.config.remediated import RemediatedConfig, DeploymentMode
from uwam.data.kalshi_client import KalshiClient
from uwam.data.market_discovery import discover_contracts
from uwam.forecasts.tmax_extractor import extract_member_tmax_v3
from uwam.features.geometry import compute_geometry_features
from uwam.signals.scorer import FracInScorer
from uwam.risk.sizing import kalshi_fee
from uwam.execution import (
    OrderIntent, QuoteSnapshot, ScoreSnapshot,
    OrderExecutor, ExecutionLogger,
)
from uwam.stations.registry import StationRegistry
from uwam.daemon.state import DaemonState

logger = logging.getLogger(__name__)

# ── Signal filter thresholds ──
# Threshold chosen via walk-forward optimization on PAST data only
# (see scripts/honest_backtest.py). Walk-forward consistently selects
# 0.55-0.70; we use 0.55 as the converged value with full training data.
# Old value 0.50 was in-sample selected (circular).
MIN_FRAC_IN = 0.55
MAX_YES_PRICE_DISCOVERY = 0.30  # YES < 30c (NO > 70c)

# Cities excluded via walk-forward: negative OOS PnL with sufficient sample.
# Denver excluded 44% of walk-forward months. Boston/Phoenix have negative
# OOS PnL but too few trades for statistical significance.
CITY_EXCLUDE_WF = {"Boston", "Phoenix"}

# ── Sizing: fixed notional ──
# Walk-forward sizing research (scripts/sizing_research.py) tested 16
# strategies. Fixed $50 is the sweet spot: Sharpe 4.896, drawdown 8.6%,
# near-identical risk-adjusted return to Kelly but simpler, no probability
# estimation needed, and no compounding risk.
# Kelly/proportional hit the hard cap anyway because calibrated p_no is
# 0.94-1.00 for qualifying contracts — the Kelly fraction is irrelevant.
FIXED_NOTIONAL = 50.0
MAX_PER_TRADE = 200.0

# Legacy Kelly tiers kept for backward compatibility only
KELLY_TIERS = [
    (0.80, 0.06),
    (0.60, 0.04),
    (0.50, 0.03),
]

# ── Risk caps (per cycle, layered on top of state-level tracking) ──
MAX_DAILY_NOTIONAL = 500.0
MAX_CITY_NOTIONAL = 200.0
MIN_BALANCE_DOLLARS = 50.0
MIN_VALID_MEMBERS = 30
ENSEMBLE_TIMEOUT = 15.0

# ── Price drift guard ──
QUOTE_DRIFT_MAX_CENTS = 2


@dataclass
class CycleSummary:
    """Summary of one completed signal cycle."""
    cycle_id: str
    target_date: str
    window_name: str
    n_discovered: int = 0
    n_after_quote_filter: int = 0
    n_scored: int = 0
    n_after_frac_filter: int = 0
    n_after_dedup: int = 0
    n_orders_attempted: int = 0
    n_filled: int = 0
    n_failed: int = 0
    total_notional: float = 0.0
    new_tickers: list[str] = field(default_factory=list)
    city_notionals: dict[str, float] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    balance_before: float | None = None
    balance_after: float | None = None
    skipped_cities: list[str] = field(default_factory=list)


def compute_daemon_size(frac_in: float, no_price: float, bankroll: float) -> int:
    """Kelly-by-tier sizing (legacy). Returns number of NO contracts.

    Args:
        frac_in: Fraction of ensemble members inside the bracket (0-1).
        no_price: NO price in dollars (0-1).
        bankroll: Current account equity in dollars.

    Returns:
        Number of NO contracts to buy (0 if invalid).
    """
    if no_price <= 0.01 or no_price >= 0.99:
        return 0

    # Find matching tier (tiers are sorted descending by threshold)
    max_pct = 0.03  # default conservative
    for threshold, pct in KELLY_TIERS:
        if frac_in >= threshold:
            max_pct = pct
            break

    alloc = bankroll * max_pct
    alloc = min(alloc, MAX_PER_TRADE)
    n = int(alloc / no_price)
    return max(0, n)


# ── Calibrated Kelly sizing ──
# Correct binary Kelly formula for NO contract bought at q_NO:
#   f* = (p_NO - q_NO) / (1 - q_NO)
# where p_NO = calibrated probability NO wins, q_NO = fill price.
# Apply quarter-Kelly: f_actual = 0.25 * f*
# Hard cap: min(f_actual * bankroll, MAX_PER_TRADE)
KELLY_FRACTION = 0.25
MIN_EV_PER_CONTRACT_SIZING = 0.02  # $0.02 EV threshold to trade


def compute_calibrated_size(
    p_no: float,
    fill_price: float,
    bankroll: float,
    yes_price_cents: int,
    n_tentative: int = 1,
    fee_rate: float = 0.07,
) -> int:
    """Calibrated quarter-Kelly sizing. Returns number of NO contracts.

    Uses the correct binary Kelly formula:
        f* = (p_NO - q_NO) / (1 - q_NO)
    NOT the incorrect edge/q_NO formula.

    Args:
        p_no: Calibrated probability that NO wins (= 1 - calibrator.predict(frac_in)).
        fill_price: NO fill price in dollars (q_NO, 0-1 scale).
        bankroll: Current account equity in dollars.
        yes_price_cents: YES price in cents (for fee computation).
        n_tentative: Tentative contract count for fee estimation.
        fee_rate: Kalshi fee rate.

    Returns:
        Number of NO contracts (0 if no edge or insufficient EV).
    """
    if fill_price <= 0.01 or fill_price >= 0.99:
        return 0
    if p_no <= fill_price:
        return 0  # no edge

    # Check EV threshold (net of fees)
    from uwam.contracts.semantics import kalshi_entry_fee
    fee_est = kalshi_entry_fee(max(n_tentative, 1), yes_price_cents, fee_rate)
    fee_per = fee_est / max(n_tentative, 1)
    ev_net = p_no - fill_price - fee_per
    if ev_net < MIN_EV_PER_CONTRACT_SIZING:
        return 0

    # Correct Kelly: f* = (p - q) / (1 - q)
    kelly_f = (p_no - fill_price) / (1.0 - fill_price)
    f_actual = KELLY_FRACTION * kelly_f

    alloc = min(f_actual * bankroll, MAX_PER_TRADE)
    n = int(alloc / fill_price)
    return max(0, n)


def _load_kalshi_env(root: Path) -> dict[str, str]:
    """Load API keys from .env files (UWAM + predmarket fallback)."""
    env = load_env(root / ".env")
    # Predmarket .env has the trading keys
    pred_env_path = Path("/mnt/c/Users/giaco/projects/predmarket/.env")
    if pred_env_path.exists():
        pred_env = load_env(pred_env_path)
        env.update({k: v for k, v in pred_env.items() if k not in env})
    return env


def run_signal_cycle(
    state: DaemonState,
    bankroll: float,
    target_date: date,
    window_name: str,
    root: Path,
    dry_run: bool = False,
) -> CycleSummary:
    """Run one complete signal cycle. Never raises — logs errors internally.

    Pipeline:
      discover → quote filter → ensemble fetch → frac_in score →
      frac_in filter → dedup → kelly size → risk check → execute

    Args:
        state: Current daemon state (for dedup and risk tracking).
        bankroll: Account equity in dollars.
        target_date: Contract settlement date to trade.
        window_name: Name of the active trading window.
        root: Project root directory.
        dry_run: If True, run full pipeline but don't submit orders.

    Returns:
        CycleSummary with counts and filled tickers.
    """
    cycle_id = str(uuid.uuid4())[:12]
    summary = CycleSummary(
        cycle_id=cycle_id,
        target_date=target_date.isoformat(),
        window_name=window_name,
    )

    try:
        return _run_cycle_inner(state, bankroll, target_date, root, dry_run,
                                cycle_id, summary)
    except Exception as e:
        summary.errors.append(f"cycle_crash: {e}")
        logger.error("[%s] Cycle crashed: %s", cycle_id, e, exc_info=True)
        return summary


def _run_cycle_inner(
    state: DaemonState,
    bankroll: float,
    target_date: date,
    root: Path,
    dry_run: bool,
    cycle_id: str,
    summary: CycleSummary,
) -> CycleSummary:
    """Inner cycle logic (may raise)."""

    # ── 1. Connect to Kalshi ──
    env = _load_kalshi_env(root)
    if dry_run:
        client = KalshiClient.from_env(env, mode="read")
        logger.info("[%s] Connected (DRY RUN, read-only)", cycle_id)
    else:
        client = KalshiClient.from_env(env, mode="trade")
        logger.info("[%s] Connected (LIVE trading)", cycle_id)

    # ── 2. Check balance ──
    if not dry_run:
        bal = client.get_balance()
        balance_cents = bal.get("balance", 0)
        summary.balance_before = balance_cents / 100.0
        if balance_cents < int(MIN_BALANCE_DOLLARS * 100):
            msg = f"balance_too_low: ${balance_cents / 100:.2f} < ${MIN_BALANCE_DOLLARS}"
            summary.errors.append(msg)
            logger.warning("[%s] %s", cycle_id, msg)
            return summary

    # ── 3. Get existing positions for dedup ──
    held_set = set(state.held_tickers)
    if not dry_run:
        try:
            pos = client.get_positions()
            for p in pos.get("market_positions", []):
                ticker = p.get("ticker", "")
                # Kalshi V2 uses position_fp (string) not position (int).
                # position_fp is negative for NO positions (e.g., "-44.00").
                qty_raw = p.get("position_fp", p.get("position", "0"))
                try:
                    qty = int(float(str(qty_raw)))
                except (ValueError, TypeError):
                    qty = 0
                if qty != 0 and ticker:
                    held_set.add(ticker)
            logger.info("[%s] Holding %d positions", cycle_id, len(held_set))
        except Exception as e:
            logger.warning("[%s] Position fetch failed (continuing): %s", cycle_id, e)

    # ── 4. Discover contracts ──
    # YES < 30c filter applied at discovery level.
    contracts = discover_contracts(
        client, [target_date], cities=None,
        min_yes_price=0.03,
        max_yes_price=MAX_YES_PRICE_DISCOVERY,
    )
    # B-only (brackets only, no tails)
    contracts = [c for c in contracts if c.market_type == "B"]
    # Walk-forward city exclusion (Boston, Phoenix have negative OOS PnL)
    contracts = [c for c in contracts if c.city not in CITY_EXCLUDE_WF]
    summary.n_discovered = len(contracts)
    logger.info("[%s] Discovered %d B contracts for %s (YES < %.0fc, excl %s)",
                cycle_id, len(contracts), target_date, MAX_YES_PRICE_DISCOVERY * 100,
                CITY_EXCLUDE_WF)

    # ── 5. Quote filter: bid_ask only (reject stale/illiquid) ──
    contracts = [c for c in contracts if c.price_source == "bid_ask"]
    summary.n_after_quote_filter = len(contracts)

    if not contracts:
        logger.info("[%s] No contracts after quote filter", cycle_id)
        return summary

    # ── 6. Fetch V3 ensemble + compute frac_in ──
    scorer = FracInScorer()
    qualifying = []  # list of (ScoredCandidate, DiscoveredContract)
    city_members: dict[str, np.ndarray] = {}

    for contract in contracts:
        city = contract.city

        # Fetch ensemble once per city
        if city not in city_members:
            station = StationRegistry.get(city)
            if station is None:
                city_members[city] = np.array([])
                continue
            try:
                members = extract_member_tmax_v3(
                    lat=station.lat, lon=station.lon,
                    target_date=target_date, timezone=station.tz,
                    timeout=ENSEMBLE_TIMEOUT,
                )
            except Exception as e:
                logger.warning("[%s] Ensemble fetch failed for %s: %s",
                               cycle_id, city, e)
                city_members[city] = np.array([])
                summary.skipped_cities.append(city)
                continue

            if members is None:
                logger.warning("[%s] %s: no ensemble data (API returned None)", cycle_id, city)
                city_members[city] = np.array([])
                summary.skipped_cities.append(city)
                continue

            city_members[city] = members
            valid_n = int(np.sum(np.isfinite(members)))
            logger.info("[%s] %s: %d members, mean=%.1fF, std=%.1fF",
                        cycle_id, city, valid_n,
                        float(np.nanmean(members)), float(np.nanstd(members)))

            if valid_n < MIN_VALID_MEMBERS:
                logger.warning("[%s] %s: only %d valid members (need %d), skipping city",
                               cycle_id, city, valid_n, MIN_VALID_MEMBERS)
                city_members[city] = np.array([])
                summary.skipped_cities.append(city)
                continue

        # Skip city if ensemble is empty
        members = city_members.get(city, np.array([]))
        valid_members = members[np.isfinite(members)] if len(members) > 0 else members
        if len(valid_members) < MIN_VALID_MEMBERS:
            continue

        # Compute geometry features
        features = compute_geometry_features(
            members, contract.threshold_low, contract.threshold_high,
            contract.market_type, contract.is_lower_tail,
        )
        if features is None:
            continue

        summary.n_scored += 1

        # ── 7. frac_in filter ──
        if features.frac_in < MIN_FRAC_IN:
            continue

        candidate = scorer.score_candidate(
            contract_id=contract.ticker, city=city,
            event_date=target_date.isoformat(),
            market_type=contract.market_type,
            yes_price=contract.yes_price,
            threshold_low=contract.threshold_low,
            threshold_high=contract.threshold_high,
            is_lower_tail=contract.is_lower_tail,
            features=features,
        )
        qualifying.append((candidate, contract))

    summary.n_after_frac_filter = len(qualifying)
    logger.info("[%s] %d candidates pass frac_in >= %.2f",
                cycle_id, len(qualifying), MIN_FRAC_IN)

    # ── 8. Remove held tickers (cross-cycle dedup) ──
    before_dedup = len(qualifying)
    qualifying = [(c, con) for c, con in qualifying if c.contract_id not in held_set]
    summary.n_after_dedup = len(qualifying)
    if before_dedup > len(qualifying):
        logger.info("[%s] Dedup removed %d already-held tickers",
                    cycle_id, before_dedup - len(qualifying))

    if not qualifying:
        logger.info("[%s] No new trades after filtering", cycle_id)
        return summary

    # Sort by frac_in descending (best conviction first)
    qualifying.sort(key=lambda x: x[0].score, reverse=True)

    # ── 9. Build intents with fixed-notional sizing + risk checks ──
    config = RemediatedConfig(
        mode=DeploymentMode.MICRO_LIVE if not dry_run else DeploymentMode.SHADOW,
        bankroll=bankroll,
    )

    intents = []
    for candidate, contract in qualifying:
        frac_in = candidate.features.frac_in if candidate.features else 0.5
        no_price = candidate.no_price

        # Fixed notional sizing ($50, validated via walk-forward sizing research)
        if no_price <= 0.01 or no_price >= 0.99:
            continue
        alloc = min(FIXED_NOTIONAL, MAX_PER_TRADE)
        n_contracts = int(alloc / no_price)
        if n_contracts <= 0:
            continue

        notional = n_contracts * no_price

        # Risk check: daily notional (state + this cycle so far)
        total_daily = state.daily_notional + summary.total_notional + notional
        if total_daily > MAX_DAILY_NOTIONAL:
            logger.info("[%s] Daily notional limit ($%.0f), skipping %s",
                        cycle_id, MAX_DAILY_NOTIONAL, contract.ticker)
            continue

        # Risk check: city notional (state + this cycle)
        city_used = (state.city_notional.get(contract.city, 0.0)
                     + summary.city_notionals.get(contract.city, 0.0))
        if city_used + notional > MAX_CITY_NOTIONAL:
            logger.info("[%s] City notional limit for %s, skipping %s",
                        cycle_id, contract.city, contract.ticker)
            continue

        # Re-fetch orderbook to check price drift (live mode only)
        if not dry_run:
            try:
                ob = client.get_orderbook(contract.ticker, depth=1)
                book = ob.get("orderbook", {})
                # Kalshi orderbook: {"yes": [[price, qty], ...], "no": [[price, qty], ...]}
                yes_bids = book.get("yes", [])
                if yes_bids:
                    # Best yes bid → NO ask = 100 - yes_bid
                    live_yes_bid = yes_bids[0][0] if isinstance(yes_bids[0], list) else yes_bids[0]
                    orig_yes_bid = int(round(contract.yes_bid * 100)) if contract.yes_bid else None
                    if orig_yes_bid is not None:
                        drift = abs(live_yes_bid - orig_yes_bid)
                        if drift > QUOTE_DRIFT_MAX_CENTS:
                            logger.info("[%s] Quote drift %dc for %s, skipping",
                                        cycle_id, drift, contract.ticker)
                            continue
            except Exception as e:
                logger.debug("[%s] Orderbook re-fetch failed for %s: %s (proceeding)",
                             cycle_id, contract.ticker, e)

        # Limit price: NO at ask (cross the spread for aggressive fill)
        if contract.yes_bid is not None:
            no_ask_cents = 100 - int(round(contract.yes_bid * 100))
        else:
            no_ask_cents = int(round(no_price * 100))

        fee = kalshi_fee(n_contracts, int(round(contract.yes_price * 100)), 0.07)

        # Build quote snapshot (cents)
        yb = int(round(contract.yes_bid * 100)) if contract.yes_bid is not None else None
        ya = int(round(contract.yes_ask * 100)) if contract.yes_ask is not None else None
        nb = (100 - ya) if ya is not None else None
        na = (100 - yb) if yb is not None else None
        spread = (na - nb) if (na is not None and nb is not None) else None

        quote = QuoteSnapshot(
            ticker=contract.ticker,
            snapshot_ts_utc=datetime.now(ZoneInfo("UTC")),
            yes_bid=yb, yes_ask=ya, no_bid=nb, no_ask=na,
            spread_cents=spread, price_source=contract.price_source,
        )

        score_snap = ScoreSnapshot(
            score=candidate.score, score_name=candidate.score_name,
            frac_in=candidate.features.frac_in,
            frac_above=candidate.features.frac_above,
            frac_below=candidate.features.frac_below,
            ens_mean=candidate.features.ens_mean,
            ens_std=candidate.features.ens_std,
            n_members=candidate.features.n_members,
        )

        intent = OrderIntent.create(
            cycle_id=cycle_id,
            ticker=contract.ticker,
            city=contract.city,
            event_date=target_date.isoformat(),
            target_count=n_contracts,
            limit_price_cents=no_ask_cents,
            estimated_fee_dollars=fee,
            quote=quote,
            score=score_snap,
            strategy_name="daemon_frac_in_v3",
            strategy_version="1.0.0",
            deployment_mode="live" if not dry_run else "dry_run",
        )
        intents.append(intent)
        summary.total_notional += notional
        summary.city_notionals[contract.city] = (
            summary.city_notionals.get(contract.city, 0.0) + notional
        )

        logger.info("[%s] INTENT %s | %s | frac_in=%.3f | %dx NO @%dc | $%.2f",
                    cycle_id, contract.ticker, contract.city,
                    frac_in, n_contracts, no_ask_cents, notional)

    summary.n_orders_attempted = len(intents)

    if not intents:
        logger.info("[%s] No orders to execute (all blocked by sizing/risk)", cycle_id)
        return summary

    # ── 10. Execute through safety layer ──
    exec_logger = ExecutionLogger(root / "data" / "daemon")
    executor = OrderExecutor(
        client=client,
        config=config,
        exec_logger=exec_logger,
        dry_run=dry_run,
    )

    cycle_result = executor.execute_cycle(intents)
    summary.n_filled = cycle_result.n_filled
    summary.n_failed = cycle_result.n_failed + cycle_result.n_rejected

    # Track filled tickers
    for r in cycle_result.results:
        if r.outcome == "filled":
            summary.new_tickers.append(r.intent.ticker)

    # Print execution dashboard
    _print_dashboard(cycle_id, cycle_result, dry_run)

    # Get final balance
    if not dry_run:
        try:
            bal = client.get_balance()
            summary.balance_after = bal.get("balance", 0) / 100.0
        except Exception:
            pass

    return summary


def _print_dashboard(cycle_id: str, cycle_result, dry_run: bool) -> None:
    """Print a compact execution dashboard."""
    mode = "DRY RUN" if dry_run else "LIVE"
    print(f"\n  {'#':>2s}  {'Ticker':<28s} {'City':<12s} {'frac_in':>7s} "
          f"{'NO':>5s} {'Cts':>4s} {'Cost':>7s} {'Result':<10s}")
    print(f"  {'-' * 80}")

    for i, r in enumerate(cycle_result.results):
        intent = r.intent
        no_p = intent.limit_price_cents / 100.0
        frac = intent.score.frac_in
        print(f"  {i+1:>2d}  {intent.ticker:<28s} {intent.city:<12s} "
              f"{frac:>7.3f} "
              f"${no_p:.2f} "
              f"{intent.target_count:>4d} "
              f"${intent.max_cost_cents/100:>6.2f} "
              f"{r.outcome:<10s}")

    print(f"\n  [{mode}] Filled: {cycle_result.n_filled} | "
          f"Cancelled: {cycle_result.n_cancelled} | "
          f"Dry run: {cycle_result.n_dry_run} | "
          f"Failed: {cycle_result.n_failed}")
