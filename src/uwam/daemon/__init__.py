"""UWAM daemon — automated frac_in weather trading on Kalshi.

Modules:
  scheduler — Trading window logic and sleep calculations
  state     — Persistent daemon state (survives restarts)
  cycle     — Single signal cycle (discover → score → filter → execute)
"""
