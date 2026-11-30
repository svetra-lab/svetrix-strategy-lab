"""Evaluation harness: cost sweep, baseline controls and metric checks.

Engine-agnostic. It works on trade records produced by any backtester, so the ADR-012 cost model
and the recorded spread table plug in later through a cost function. Money is integer paise.
"""
