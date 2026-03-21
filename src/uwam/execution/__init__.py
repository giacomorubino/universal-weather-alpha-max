"""UWAM V1 Execution Layer — aggressive NO at ask.

Modules:
  order_intent     — OrderIntent, QuoteSnapshot, ScoreSnapshot
  market_checks    — Pre-order safety checks (fail-closed)
  order_state      — Order state machine (CREATED → FILLED/REJECTED/etc)
  order_executor   — Orchestrator: checks → submit → verify → log
  order_verifier   — Post-order verification
  execution_logger — Structured JSONL logging
"""
from uwam.execution.order_intent import OrderIntent, QuoteSnapshot, ScoreSnapshot
from uwam.execution.order_state import OrderStatus, OrderRecord, OrderStateMachine
from uwam.execution.order_executor import OrderExecutor, OrderResult, CycleResult
from uwam.execution.market_checks import run_all_checks, PreOrderCheckSummary
from uwam.execution.order_verifier import OrderVerifier, VerificationResult
from uwam.execution.execution_logger import ExecutionLogger

__all__ = [
    "OrderIntent", "QuoteSnapshot", "ScoreSnapshot",
    "OrderStatus", "OrderRecord", "OrderStateMachine",
    "OrderExecutor", "OrderResult", "CycleResult",
    "run_all_checks", "PreOrderCheckSummary",
    "OrderVerifier", "VerificationResult",
    "ExecutionLogger",
]
