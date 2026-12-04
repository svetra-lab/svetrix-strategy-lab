"""H-011: monthly rotation across four NSE factor indices against Nifty 50 total return.

Everything here follows ``hypotheses/H-011.yaml``, which was merged before this code was written.
The hypothesis leaves some details to the experiment, and they are fixed here, in code and in the
config, before any run:

* Indices: Nifty200 Momentum 30, Nifty100 Low Volatility 30, Nifty200 Quality 30 and Nifty Alpha 50
  total-return series, read from the index store. The benchmark is Nifty 50 total return. Rows
  after 2025-12-31 are dropped at load, so the 2026 hold-out cannot enter (D-071).
* Signal: at each month-end close, the return of each factor index from the month-end ``L`` months
  back to the previous month-end (the L-1 return: the most recent month is skipped). The highest
  return is held. If all four are negative the cash proxy is held. Ties go to the first index in the
  order momentum, low volatility, quality, alpha.
* Execution: the decision uses the month-end close. The series hold closes only, so the position
  changes at the close of the next trading day (the registered next-day open is not available) and
  earns the returns after that close. Never the decision close.
* Cash proxy: a fixed annual rate (``cash_annual_percent``) accrued daily. The registered
  arbitrage-fund series is not in the data store, so this is an assumption and is labelled.
* Costs (assumed, not from the verified cost table, which has no equity cash rows): on a change of
  position, every leg (sell the old holding, buy the new one) pays delivery STT of 0.10% and
  slippage of 5 basis points, a buy also pays stamp duty of 0.015%, and each order pays a Rs 20
  brokerage with 18% GST on a Rs 1,00,000 account. The cash-proxy leg pays the same, which is
  conservative. While held, an index pays an annual drag for fund expense and tracking
  difference: 0.30% for a factor index and 0.10% for the benchmark.
* Windows (ADR-010): develop 2021-01-01 to 2025-06-30, validate 2025-07-01 to 2025-12-31. Data
  before 2021 is used only to compute signals.
* Statistics: annualised Sharpe from daily net returns with a zero risk-free rate, maximum drawdown
  of the compounded series, annual return, and the deflated Sharpe ratio from svetrix-core at the
  registered trial count of four (lookbacks 3, 6, 9 and 12). Each run is one trial. The other
  three lookbacks are computed inside every run only to give the variance of the trial Sharpe
  ratios, and add no trial.

Nothing that depends on the data raises once a run has started (a raise still counts as a trial).
Bad parameters and an unreadable store are caught by ``preflight``.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
from svetrix_core.common.errors import SvetrixError
from svetrix_core.stats.overfitting import dsr_from_returns, psr_from_returns, sharpe_moments

from svetrix_lab.vix_premium import DEVELOP, LAST_ALLOWED, VALIDATE

FACTORS = (
    "nifty200-momentum-30-tri",
    "nifty100-low-volatility-30-tri",
    "nifty200-quality-30-tri",
    "nifty-alpha-50-tri",
)
BENCHMARK = "nifty50-tri"
CASH = "cash"
LOOKBACKS = (3, 6, 9, 12)
PRIMARY_LOOKBACK = 6
YEAR = 252
CAPITAL_RUPEES = 100_000.0
STT = 0.0010
STAMP_BUY = 0.00015
SLIPPAGE = 0.0005
STRESS_SLIPPAGE = SLIPPAGE * 1.2
BROKERAGE_RUPEES = 20.0
GST = 0.18
FACTOR_DRAG = 0.0030
BENCHMARK_DRAG = 0.0010
MAX_DRAWDOWN_LIMIT = 0.25
DSR_LIMIT = 0.95
_PARAMS = {"lookback", "cash_annual_percent"}


class FactorRotationError(SvetrixError):
    """The H-011 inputs or parameters are invalid."""


@dataclass(frozen=True)
class Series:
    dates: list[date]
    returns: dict[str, list[float]]  # daily return per index, aligned to dates (first is 0.0)
    levels: dict[str, list[float]]


def read_inputs(store: Path) -> Series:
    """The five total-return series up to LAST_ALLOWED, on the benchmark's trading calendar."""
    levels: dict[str, dict[date, float]] = {}
    for name in (BENCHMARK, *FACTORS):
        try:
            frame = pl.read_parquet(store / f"series={name}" / "part.parquet")
        except (OSError, pl.exceptions.PolarsError) as exc:
            raise FactorRotationError(f"cannot read series {name} at {store}: {exc}") from exc
        frame = frame.filter(pl.col("date") <= LAST_ALLOWED).sort("date")
        levels[name] = dict(zip(frame["date"], frame["tri"], strict=True))
    dates = sorted(levels[BENCHMARK])
    if len(dates) < 400:
        raise FactorRotationError("the store holds too few rows for this experiment")
    for name, mapping in levels.items():
        missing = [d for d in dates if d not in mapping or not mapping[d] > 0]
        if missing:
            raise FactorRotationError(f"series {name} has no usable value on {missing[0]}")
    lv = {n: [levels[n][d] for d in dates] for n in levels}
    rets = {n: [0.0, *[lv[n][i] / lv[n][i - 1] - 1 for i in range(1, len(dates))]] for n in lv}
    return Series(dates, rets, lv)


def month_end_indices(dates: list[date]) -> list[int]:
    """Index of the last trading day of each calendar month."""
    return [
        i
        for i in range(len(dates))
        if i == len(dates) - 1
        or (dates[i].year, dates[i].month) != (dates[i + 1].year, dates[i + 1].month)
    ]


def choose(data: Series, month_ends: list[int], k: int, lookback: int) -> str | None:
    """The holding decided at month-end ``k``, or None when there is not enough history."""
    if k - lookback < 0:
        return None
    recent, start = month_ends[k - 1], month_ends[k - lookback]
    scores = [(data.levels[f][recent] / data.levels[f][start] - 1, f) for f in FACTORS]
    best_score = max(s for s, _ in scores)
    if best_score < 0:
        return CASH
    return next(f for s, f in scores if s == best_score)


def positions(data: Series, lookback: int, shift: int = 0) -> list[str | None]:
    """The holding on each day, one decision lag after each month-end (plus ``shift`` more days)."""
    month_ends = month_end_indices(data.dates)
    held: list[str | None] = [None] * len(data.dates)
    current: str | None = None
    switch_at = {}
    for k, idx in enumerate(month_ends):
        pick = choose(data, month_ends, k, lookback)
        if pick is not None:
            switch_at[idx + 1 + shift] = pick
    for i in range(len(data.dates)):
        if i in switch_at:
            current = switch_at[i]
        held[i] = current
    return held


def order_cost(buy: bool, slippage: float) -> float:
    """Fraction of a Rs 1,00,000 account paid on one order."""
    brokerage = BROKERAGE_RUPEES * (1 + GST) / CAPITAL_RUPEES
    return STT + slippage + brokerage + (STAMP_BUY if buy else 0.0)


def daily_returns(
    data: Series,
    held: list[str | None],
    cash_daily: float,
    slippage: float = SLIPPAGE,
) -> list[float]:
    """Net return per day. A change of holding costs a sell of the old one and a buy of the new."""
    out = [0.0] * len(data.dates)
    for i in range(1, len(data.dates)):
        today, yesterday = held[i], held[i - 1]
        if today is None:
            continue
        # The holding set at the close of day i earns from day i + 1, so day i earns the old one.
        earned = yesterday
        if earned is None:
            ret = cash_daily
            drag = 0.0
        elif earned == CASH:
            ret, drag = cash_daily, 0.0
        else:
            ret, drag = data.returns[earned][i], FACTOR_DRAG / YEAR
        out[i] = ret - drag
        if today != yesterday:
            if yesterday is not None:
                out[i] -= order_cost(False, slippage)
            out[i] -= order_cost(True, slippage)
    return out


def benchmark_returns(data: Series) -> list[float]:
    out = [data.returns[BENCHMARK][i] - BENCHMARK_DRAG / YEAR for i in range(len(data.dates))]
    out[0] = 0.0
    return out


def window_slice(dates: list[date], window: tuple[date, date]) -> range:
    idx = [i for i, d in enumerate(dates) if window[0] <= d <= window[1]]
    return range(idx[0], idx[-1] + 1) if idx else range(0)


def sharpe(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    sd = statistics.pstdev(values)
    return 0.0 if sd == 0 else statistics.fmean(values) / sd * math.sqrt(YEAR)


def annual_return(values: list[float]) -> float:
    if not values:
        return 0.0
    growth = math.prod(1 + v for v in values)
    return growth ** (YEAR / len(values)) - 1 if growth > 0 else -1.0


def max_drawdown(values: list[float]) -> float:
    level = peak = 1.0
    worst = 0.0
    for v in values:
        level *= 1 + v
        peak = max(peak, level)
        worst = max(worst, 1 - level / peak)
    return worst


def _check_params(params: dict[str, Any]) -> dict[str, Any]:
    unknown = set(params) - _PARAMS
    if unknown:
        raise FactorRotationError(f"factor_rotation: unknown params {sorted(unknown)}")
    p = {"cash_annual_percent": 6.0, **params}
    if p.get("lookback") not in LOOKBACKS:
        raise FactorRotationError(f"params.lookback must be one of {LOOKBACKS}")
    cash = p["cash_annual_percent"]
    if isinstance(cash, bool) or not isinstance(cash, (int, float)) or not 0 <= cash <= 15:
        raise FactorRotationError("params.cash_annual_percent must be a number from 0 to 15")
    return p


def preflight(params: dict[str, Any], seed: int, snapshot: Path) -> list[str]:
    problems: list[str] = []
    try:
        _check_params(params)
    except FactorRotationError as exc:
        problems.append(str(exc))
    if not problems:
        try:
            data = read_inputs(snapshot)
            if data.dates[-1] > LAST_ALLOWED:
                problems.append(f"data after {LAST_ALLOWED}: hold-out")
            cash_daily = (1 + params.get("cash_annual_percent", 6.0) / 100) ** (1 / YEAR) - 1
            for lb in LOOKBACKS:
                held = positions(data, lb)
                daily_returns(data, held, cash_daily)
        except FactorRotationError as exc:
            problems.append(str(exc))
    return problems


def _window_stats(values: list[float], idx: range) -> dict[str, float]:
    part = [values[i] for i in idx]
    return {
        "sharpe": sharpe(part),
        "annual_return": annual_return(part),
        "max_drawdown": max_drawdown(part),
        "n": len(part),
    }


def run(params: dict[str, Any], seed: int, snapshot: Path):
    from svetrix_lab.experiments import ExperimentResult

    p = _check_params(params)
    lookback = p["lookback"]
    cash_daily = (1 + p["cash_annual_percent"] / 100) ** (1 / YEAR) - 1
    data = read_inputs(snapshot)
    dev, val = window_slice(data.dates, DEVELOP), window_slice(data.dates, VALIDATE)

    held = positions(data, lookback)
    strat = daily_returns(data, held, cash_daily)
    bench = benchmark_returns(data)
    # Trial Sharpe ratios for the DSR variance, per period, develop window, one per lookback.
    trial_sharpes = []
    for lb in LOOKBACKS:
        r = daily_returns(data, positions(data, lb), cash_daily)
        part = [r[i] for i in dev]
        trial_sharpes.append(sharpe_moments(part)[0])
    dev_returns = [strat[i] for i in dev]

    metrics: dict[str, Any] = {
        "lookback": lookback,
        "is_primary_rule": lookback == PRIMARY_LOOKBACK,
        "cash_annual_percent_is_assumed": p["cash_annual_percent"],
        "costs_are_assumed": True,
        "decision_to_trade_lag": "next trading day close",
    }
    for name, idx in (("develop", dev), ("validate", val)):
        s, b = _window_stats(strat, idx), _window_stats(bench, idx)
        cash_ret = annual_return([cash_daily] * len(idx))
        metrics[f"{name}.n_days"] = s["n"]
        metrics[f"{name}.rotation.sharpe"] = round(s["sharpe"], 4)
        metrics[f"{name}.rotation.annual_return_percent"] = round(100 * s["annual_return"], 2)
        metrics[f"{name}.rotation.max_drawdown_percent"] = round(100 * s["max_drawdown"], 2)
        metrics[f"{name}.benchmark.sharpe"] = round(b["sharpe"], 4)
        metrics[f"{name}.benchmark.annual_return_percent"] = round(100 * b["annual_return"], 2)
        metrics[f"{name}.benchmark.max_drawdown_percent"] = round(100 * b["max_drawdown"], 2)
        metrics[f"{name}.cash_proxy.annual_return_percent"] = round(100 * cash_ret, 2)

    month_ends = month_end_indices(data.dates)
    chosen = [positions(data, lookback)[i] for i in dev]
    metrics["develop.switches"] = sum(1 for a, b in zip(chosen, chosen[1:], strict=False) if a != b)
    metrics["develop.months_in_cash_percent"] = round(
        100 * sum(1 for c in chosen if c == CASH) / max(len(chosen), 1), 1
    )
    for f in (*FACTORS, CASH):
        metrics[f"develop.days_in.{f}"] = sum(1 for c in chosen if c == f)
    metrics["develop.month_ends"] = len([m for m in month_ends if dev[0] <= m <= dev[-1]])

    # Stresses: decisions one trading day later, and slippage 20% higher. Both on develop.
    shifted = daily_returns(data, positions(data, lookback, shift=1), cash_daily)
    slipped = daily_returns(data, held, cash_daily, STRESS_SLIPPAGE)
    sh_sharpe = sharpe([shifted[i] for i in dev])
    sl_sharpe = sharpe([slipped[i] for i in dev])
    bench_dev_sharpe = sharpe([bench[i] for i in dev])
    metrics["develop.shifted_decision.sharpe"] = round(sh_sharpe, 4)
    metrics["develop.higher_slippage.sharpe"] = round(sl_sharpe, 4)

    dsr_value = dsr_from_returns(dev_returns, trial_sharpes)
    metrics["develop.psr_against_zero"] = round(psr_from_returns(dev_returns, 0.0), 4)
    metrics["develop.dsr_at_4_trials"] = round(dsr_value, 4)
    metrics["develop.trial_sharpes_daily"] = ", ".join(f"{s:.5f}" for s in trial_sharpes)

    dev_s, val_s = _window_stats(strat, dev), _window_stats(bench, dev)
    val_r, val_b = _window_stats(strat, val), _window_stats(bench, val)
    conditions = {
        "develop.sharpe_above_benchmark": dev_s["sharpe"] > val_s["sharpe"],
        "validate.sharpe_above_benchmark": val_r["sharpe"] > val_b["sharpe"],
        "develop.drawdown_within_limit": dev_s["max_drawdown"] <= MAX_DRAWDOWN_LIMIT,
        "develop.return_above_cash_proxy": dev_s["annual_return"]
        > annual_return([cash_daily] * len(dev)),
        "stress.shifted_decision_keeps_sign": sh_sharpe > bench_dev_sharpe,
        "stress.higher_slippage_keeps_sign": sl_sharpe > bench_dev_sharpe,
        "develop.dsr_at_least_0.95": dsr_value >= DSR_LIMIT,
    }
    metrics.update(conditions)
    metrics["passes_all_failure_conditions"] = all(conditions.values())
    return ExperimentResult(metrics=metrics, trade_count=metrics["develop.switches"])
