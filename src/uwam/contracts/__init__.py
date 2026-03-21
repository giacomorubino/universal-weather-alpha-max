"""Canonical Kalshi weather contract semantics.

This is the single source of truth for how every Kalshi daily high temperature
contract settles. All replay, live, feature, and PnL code MUST use this module.

Semantics verified against 41,343 settled markets (settled_markets.parquet).
"""
from uwam.contracts.semantics import (
    ContractType,
    ContractSemantics,
    parse_contract_semantics,
    settles_yes,
    no_pnl_per_contract,
    kalshi_entry_fee,
)
