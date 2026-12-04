"""H-004: three technical rules on NIFTY 50 daily bars against buy-and-hold of its total return.

Everything here follows ``hypotheses/H-004.yaml``, which was merged before this code was written:

* Signals use only the daily open, high, low and close of the NIFTY 50 price index up to the
  decision close. Rule T is long when the close is above its 200-day simple average of closes (the
  decision day included). Rule B turns long after a close above the highest high of the previous 20
  days and flat after a close below the lowest low of the previous 10 days, and otherwise keeps its
  state, starting flat. Rule M is long when the 252-day return of the close is above zero. A rule
  without enough history is flat.
* The signal at a close sets the position at the close of the next trading day, and the position
  earns the Nifty 50 total-return series after that close. Long or cash, never short.
* Costs are assumed (as H-011): a purchase pays STT 0.10%, stamp duty 0.015%, 5 basis points of
  slippage and Rs 20 brokerage with GST on a Rs 1,00,000 account; a sale pays the same without
  stamp duty. A held position pays 0.10% a year; a flat period earns 6.0% a year. The benchmark
  pays the same drag and one purchase.
* Windows (ADR-010): develop 2021-01-01 to 2025-06-30, validate 2025-07-01 to 2025-12-31. Rows
  after 2025-12-31 are dropped at load, so the 2026 hold-out cannot enter (D-071). Data before
  2021 only gives the signals their history.
* The deflated Sharpe ratio uses the three rules' develop Sharpe ratios, computed inside every run
  for its variance only. Each run is one trial and H-004 has three.

Nothing that depends on the data raises once a run has started (a raise still counts as a trial).
Bad parameters and an unreadable store are caught by ``preflight``.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
from svetrix_core.common.errors import SvetrixError
from svetrix_core.stats.overfitting import dsr_from_returns, psr_from_returns, sharpe_moments

from svetrix_lab import factor_rotation as fr
from svetrix_lab.vix_premium import DEVELOP, LAST_ALLOWED, VALIDATE

RULES = ("T", "B", "M")
SMA_DAYS = 200
ENTRY_DAYS = 20
EXIT_DAYS = 10
MOMENTUM_DAYS = 252
CASH_ANNUAL = 0.06
HELD_DRAG = fr.BENCHMARK_DRAG
MAX_DRAWDOWN_LIMIT = 0.25
DSR_LIMIT = 0.95
_PARAMS = {"rule"}


class TechnicalRulesError(SvetrixError):
    """The H-004 inputs or parameters are invalid."""


@dataclass(frozen=True)
class Bars:
    dates: list[date]
    high: list[float]
    low: list[float]
    close: list[float]
    returns: list[float]  # total-return series, daily, first is 0.0


def read_inputs(store: Path) -> Bars:
    """Price bars and total returns up to LAST_ALLOWED, which must share one calendar."""
    try:
        px = pl.read_parquet(store / "series=nifty50-price" / "part.parquet")
        tri = pl.read_parquet(store / f"series={fr.BENCHMARK}" / "part.parquet")
    except (OSError, pl.exceptions.PolarsError) as exc:
        raise TechnicalRulesError(f"cannot read the index store at {store}: {exc}") from exc
    px = px.filter(pl.col("date") <= LAST_ALLOWED).sort("date")
    tri = tri.filter(pl.col("date") <= LAST_ALLOWED).sort("date")
    dates = px["date"].to_list()
    if len(dates) < 400:
        raise TechnicalRulesError("the store holds too few rows for this experiment")
    if dates != tri["date"].to_list():
        raise TechnicalRulesError("the price and total-return series are on different days")
    high, low, close = (px[c].to_list() for c in ("high", "low", "close"))
    level = tri["tri"].to_list()
    for name, values in (("high", high), ("low", low), ("close", close), ("tri", level)):
        if any(v is None or not v > 0 for v in values):
            raise TechnicalRulesError(f"the {name} column has an unusable value")
    returns = [0.0, *[level[i] / level[i - 1] - 1 for i in range(1, len(level))]]
    return Bars(dates, high, low, close, returns)


def signals(bars: Bars, rule: str) -> list[bool]:
    """True where the rule says long, using nothing after that day's close."""
    n = len(bars.dates)
    out = [False] * n
    state = False
    for i in range(n):
        if rule == "T":
            if i >= SMA_DAYS - 1:
                out[i] = bars.close[i] > statistics.fmean(bars.close[i - SMA_DAYS + 1 : i + 1])
        elif rule == "M":
            if i >= MOMENTUM_DAYS:
                out[i] = bars.close[i] / bars.close[i - MOMENTUM_DAYS] - 1 > 0
        else:
            if i >= ENTRY_DAYS and bars.close[i] > max(bars.high[i - ENTRY_DAYS : i]):
                state = True
            elif i >= EXIT_DAYS and bars.close[i] < min(bars.low[i - EXIT_DAYS : i]):
                state = False
            out[i] = state
    return out


def positions(signal: list[bool], shift: int = 0) -> list[bool]:
    """Position held from each day's close: the previous day's signal (plus ``shift`` days)."""
    lag = 1 + shift
    return [signal[i - lag] if i >= lag else False for i in range(len(signal))]


def daily_returns(bars: Bars, held: list[bool], slippage: float = fr.SLIPPAGE) -> list[float]:
    cash = (1 + CASH_ANNUAL) ** (1 / fr.YEAR) - 1
    out = [0.0] * len(bars.dates)
    for i in range(1, len(bars.dates)):
        out[i] = bars.returns[i] - HELD_DRAG / fr.YEAR if held[i - 1] else cash
        if held[i] != held[i - 1]:
            out[i] -= fr.order_cost(held[i], slippage)
    return out


def benchmark_returns(bars: Bars, buy_on: int) -> list[float]:
    """Buy and hold, with one purchase cost on day index ``buy_on``."""
    out = [r - HELD_DRAG / fr.YEAR for r in bars.returns]
    out[0] = 0.0
    out[buy_on] -= fr.order_cost(True, fr.SLIPPAGE)
    return out


def _check_params(params: dict[str, Any]) -> dict[str, Any]:
    unknown = set(params) - _PARAMS
    if unknown:
        raise TechnicalRulesError(f"technical_rules: unknown params {sorted(unknown)}")
    if params.get("rule") not in RULES:
        raise TechnicalRulesError(f"params.rule must be one of {RULES}")
    return params


def preflight(params: dict[str, Any], seed: int, snapshot: Path) -> list[str]:
    problems: list[str] = []
    try:
        _check_params(params)
    except TechnicalRulesError as exc:
        problems.append(str(exc))
    if not problems:
        try:
            bars = read_inputs(snapshot)
            if bars.dates[-1] > LAST_ALLOWED:
                problems.append(f"data after {LAST_ALLOWED}: hold-out")
            if not fr.window_slice(bars.dates, DEVELOP) or not fr.window_slice(
                bars.dates, VALIDATE
            ):
                problems.append("the store does not cover both windows")
            for rule in RULES:
                daily_returns(bars, positions(signals(bars, rule)))
        except TechnicalRulesError as exc:
            problems.append(str(exc))
    return problems


def run(params: dict[str, Any], seed: int, snapshot: Path):
    from svetrix_lab.experiments import ExperimentResult

    rule = _check_params(params)["rule"]
    bars = read_inputs(snapshot)
    dev = fr.window_slice(bars.dates, DEVELOP)
    val = fr.window_slice(bars.dates, VALIDATE)
    signal = signals(bars, rule)
    held = positions(signal)
    strat = daily_returns(bars, held)
    bench = benchmark_returns(bars, dev[0])
    cash = (1 + CASH_ANNUAL) ** (1 / fr.YEAR) - 1

    trial_sharpes = []
    for other in RULES:
        r = daily_returns(bars, positions(signals(bars, other)))
        trial_sharpes.append(sharpe_moments([r[i] for i in dev])[0])

    metrics: dict[str, Any] = {
        "rule": rule,
        "costs_are_assumed": True,
        "cash_annual_percent_is_assumed": 100 * CASH_ANNUAL,
    }
    stats: dict[str, dict[str, float]] = {}
    for name, idx in (("develop", dev), ("validate", val)):
        for who, series in (("rule", strat), ("benchmark", bench)):
            part = [series[i] for i in idx]
            s = {
                "sharpe": fr.sharpe(part),
                "annual_return": fr.annual_return(part),
                "max_drawdown": fr.max_drawdown(part),
            }
            stats[f"{name}.{who}"] = s
            metrics[f"{name}.{who}.sharpe"] = round(s["sharpe"], 4)
            metrics[f"{name}.{who}.annual_return_percent"] = round(100 * s["annual_return"], 2)
            metrics[f"{name}.{who}.max_drawdown_percent"] = round(100 * s["max_drawdown"], 2)
        metrics[f"{name}.n_days"] = len(idx)
        invested = sum(1 for i in idx if held[i])
        metrics[f"{name}.days_invested_percent"] = round(100 * invested / max(len(idx), 1), 1)
        metrics[f"{name}.entries"] = sum(1 for i in idx if held[i] and not held[i - 1])

    shifted = daily_returns(bars, positions(signal, shift=1))
    slipped = daily_returns(bars, held, fr.STRESS_SLIPPAGE)
    sh_shifted = fr.sharpe([shifted[i] for i in dev])
    sh_slipped = fr.sharpe([slipped[i] for i in dev])
    metrics["develop.shifted_signal.sharpe"] = round(sh_shifted, 4)
    metrics["develop.higher_slippage.sharpe"] = round(sh_slipped, 4)

    dev_returns = [strat[i] for i in dev]
    dsr_value = dsr_from_returns(dev_returns, trial_sharpes)
    metrics["develop.psr_against_zero"] = round(psr_from_returns(dev_returns, 0.0), 4)
    metrics["develop.dsr_at_3_trials"] = round(dsr_value, 4)
    metrics["develop.trial_sharpes_daily"] = ", ".join(f"{s:.5f}" for s in trial_sharpes)

    bench_dev = stats["develop.benchmark"]["sharpe"]
    conditions = {
        "develop.sharpe_above_benchmark": stats["develop.rule"]["sharpe"] > bench_dev,
        "validate.sharpe_above_benchmark": stats["validate.rule"]["sharpe"]
        > stats["validate.benchmark"]["sharpe"],
        "develop.drawdown_within_limit": stats["develop.rule"]["max_drawdown"]
        <= MAX_DRAWDOWN_LIMIT,
        "develop.return_above_cash_proxy": stats["develop.rule"]["annual_return"]
        > fr.annual_return([cash] * len(dev)),
        "stress.shifted_signal_keeps_sign": sh_shifted > bench_dev,
        "stress.higher_slippage_keeps_sign": sh_slipped > bench_dev,
        "develop.dsr_at_least_0.95": dsr_value >= DSR_LIMIT,
    }
    metrics.update(conditions)
    metrics["passes_all_failure_conditions"] = all(conditions.values())
    return ExperimentResult(metrics=metrics, trade_count=metrics["develop.entries"])
