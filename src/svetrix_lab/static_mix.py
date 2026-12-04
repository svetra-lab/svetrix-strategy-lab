"""H-020: a monthly-rebalanced Nifty and gold mix against buy-and-hold of the Nifty total return.

Everything here follows ``hypotheses/H-020.yaml``, which was merged before this code was written:

* Data: the snapshot built by ``mix_snapshot`` (Nifty 50 total return and split-adjusted GOLDBEES
  closes, days present in both, nothing after 2025-12-31).
* Arm S targets 50% Nifty and 50% gold. Arm F targets 50% for an asset whose close is above its
  200-day simple average (the decision day included) and 0% for that half otherwise, the rest in
  cash. For Nifty the close is the total-return level.
* Targets are decided on the last trading day of each month and traded at the close of the next
  trading day. Between rebalances the weights drift with prices.
* Costs (assumed): each order pays 0.10% STT and 5 basis points of slippage on the traded value,
  a buy also 0.015% stamp duty, and Rs 20 brokerage with GST on a Rs 1,00,000 account. The Nifty
  holding pays 0.10% a year, gold none (the price is the fund's own), cash earns 6.0% a year. The
  benchmark pays the drag and one purchase.
* Windows (ADR-010): develop 2021-01-01 to 2025-06-30, validate 2025-07-01 to 2025-12-31.
* The deflated Sharpe ratio uses the two arms' develop Sharpe ratios, computed inside every run
  for its variance only. Each run is one trial and H-020 has two.

Nothing that depends on the data raises once a run has started (a raise still counts as a trial).
Bad parameters and an unreadable snapshot are caught by ``preflight``.
"""

from __future__ import annotations

import json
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

ARMS = ("S", "F")
ASSETS = ("nifty", "gold")
TARGET = 0.5
SMA_DAYS = 200
CASH_ANNUAL = 0.06
DRAG = {"nifty": fr.BENCHMARK_DRAG, "gold": 0.0}
BROKERAGE_FRACTION = fr.BROKERAGE_RUPEES * (1 + fr.GST) / fr.CAPITAL_RUPEES
DSR_LIMIT = 0.95
_PARAMS = {"arm"}


class StaticMixError(SvetrixError):
    """The H-020 inputs or parameters are invalid."""


@dataclass(frozen=True)
class Prices:
    dates: list[date]
    level: dict[str, list[float]]


def read_inputs(snapshot: Path) -> Prices:
    try:
        gold = pl.read_parquet(snapshot / "series=gold" / "part.parquet").sort("date")
        tri = pl.read_parquet(snapshot / "series=nifty50-tri" / "part.parquet").sort("date")
        cut = json.loads((snapshot / "SNAPSHOT.json").read_text(encoding="utf-8"))["cut_off"]
    except (OSError, KeyError, ValueError, pl.exceptions.PolarsError) as exc:
        raise StaticMixError(f"cannot read the snapshot at {snapshot}: {exc}") from exc
    dates = gold["date"].to_list()
    if date.fromisoformat(cut) > LAST_ALLOWED or (dates and dates[-1] > LAST_ALLOWED):
        raise StaticMixError(f"snapshot holds data after {LAST_ALLOWED}: hold-out")
    if dates != tri["date"].to_list():
        raise StaticMixError("the two series are on different days")
    if len(dates) < 400:
        raise StaticMixError("the snapshot holds too few rows")
    level = {"nifty": tri["tri"].to_list(), "gold": gold["close"].to_list()}
    if any(v is None or not v > 0 for values in level.values() for v in values):
        raise StaticMixError("a series has an unusable value")
    return Prices(dates, level)


def targets(prices: Prices, i: int, arm: str) -> dict[str, float] | None:
    """Target weights decided at the close of day ``i``, or None while history is too short."""
    if arm == "S":
        return {a: TARGET for a in ASSETS}
    if i < SMA_DAYS - 1:
        return None
    out = {}
    for asset in ASSETS:
        series = prices.level[asset]
        above = series[i] > statistics.fmean(series[i - SMA_DAYS + 1 : i + 1])
        out[asset] = TARGET if above else 0.0
    return out


def schedule(prices: Prices, arm: str, shift: int = 0) -> dict[int, dict[str, float]]:
    """Execution day index to target weights: one day after each month-end, plus ``shift``."""
    out = {}
    for i in fr.month_end_indices(prices.dates):
        wanted = targets(prices, i, arm)
        day = i + 1 + shift
        if wanted is not None and day < len(prices.dates):
            out[day] = wanted
    return out


@dataclass(frozen=True)
class Simulation:
    returns: list[float]
    weights: list[dict[str, float]]
    turnover: list[float]  # traded value as a share of the portfolio, per day


def simulate(
    prices: Prices, plan: dict[int, dict[str, float]], slippage: float = fr.SLIPPAGE
) -> Simulation:
    cash_daily = (1 + CASH_ANNUAL) ** (1 / fr.YEAR) - 1
    held = {a: 0.0 for a in ASSETS}
    cash = 1.0
    returns, weights, turnover = [0.0], [{a: 0.0 for a in ASSETS}], [0.0]
    for i in range(1, len(prices.dates)):
        before = cash + sum(held.values())
        for a in ASSETS:
            growth = prices.level[a][i] / prices.level[a][i - 1] - DRAG[a] / fr.YEAR
            held[a] *= growth
        cash *= 1 + cash_daily
        traded = 0.0
        if i in plan:
            total = cash + sum(held.values())
            cost = 0.0
            for a in ASSETS:
                change = plan[i][a] * total - held[a]
                if abs(change) <= 1e-12:
                    continue
                rate = fr.STT + slippage + (fr.STAMP_BUY if change > 0 else 0.0)
                cost += abs(change) * rate + BROKERAGE_FRACTION
                traded += abs(change) / total
            after = total - cost
            held = {a: plan[i][a] * after for a in ASSETS}
            cash = after - sum(held.values())
        value = cash + sum(held.values())
        returns.append(value / before - 1)
        weights.append({a: held[a] / value for a in ASSETS})
        turnover.append(traded)
    return Simulation(returns, weights, turnover)


def benchmark_returns(prices: Prices, buy_on: int) -> list[float]:
    nifty = prices.level["nifty"]
    out = [
        0.0,
        *[nifty[i] / nifty[i - 1] - 1 - DRAG["nifty"] / fr.YEAR for i in range(1, len(nifty))],
    ]
    out[buy_on] -= fr.order_cost(True, fr.SLIPPAGE)
    return out


def _check_params(params: dict[str, Any]) -> dict[str, Any]:
    unknown = set(params) - _PARAMS
    if unknown:
        raise StaticMixError(f"static_mix: unknown params {sorted(unknown)}")
    if params.get("arm") not in ARMS:
        raise StaticMixError(f"params.arm must be one of {ARMS}")
    return params


def preflight(params: dict[str, Any], seed: int, snapshot: Path) -> list[str]:
    problems: list[str] = []
    try:
        _check_params(params)
    except StaticMixError as exc:
        problems.append(str(exc))
    if not problems:
        try:
            prices = read_inputs(snapshot)
            if not fr.window_slice(prices.dates, DEVELOP) or not fr.window_slice(
                prices.dates, VALIDATE
            ):
                problems.append("the snapshot does not cover both windows")
            for arm in ARMS:
                simulate(prices, schedule(prices, arm))
        except StaticMixError as exc:
            problems.append(str(exc))
    return problems


def run(params: dict[str, Any], seed: int, snapshot: Path):
    from svetrix_lab.experiments import ExperimentResult

    arm = _check_params(params)["arm"]
    prices = read_inputs(snapshot)
    dev = fr.window_slice(prices.dates, DEVELOP)
    val = fr.window_slice(prices.dates, VALIDATE)
    sim = simulate(prices, schedule(prices, arm))
    bench = benchmark_returns(prices, dev[0])
    cash_daily = (1 + CASH_ANNUAL) ** (1 / fr.YEAR) - 1

    trial_sharpes = []
    for other in ARMS:
        r = simulate(prices, schedule(prices, other)).returns
        trial_sharpes.append(sharpe_moments([r[i] for i in dev])[0])

    metrics: dict[str, Any] = {
        "arm": arm,
        "costs_are_assumed": True,
        "cash_annual_percent_is_assumed": 100 * CASH_ANNUAL,
    }
    stats: dict[str, dict[str, float]] = {}
    for name, idx in (("develop", dev), ("validate", val)):
        for who, series in (("mix", sim.returns), ("benchmark", bench)):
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
        for a in ASSETS:
            metrics[f"{name}.average_weight_percent.{a}"] = round(
                100 * statistics.fmean(sim.weights[i][a] for i in idx), 1
            )
        metrics[f"{name}.turnover_percent"] = round(100 * sum(sim.turnover[i] for i in idx), 1)

    shifted = simulate(prices, schedule(prices, arm, shift=1)).returns
    slipped = simulate(prices, schedule(prices, arm), fr.STRESS_SLIPPAGE).returns
    sh_shifted = fr.sharpe([shifted[i] for i in dev])
    sh_slipped = fr.sharpe([slipped[i] for i in dev])
    metrics["develop.shifted_rebalance.sharpe"] = round(sh_shifted, 4)
    metrics["develop.higher_slippage.sharpe"] = round(sh_slipped, 4)

    dev_returns = [sim.returns[i] for i in dev]
    dsr_value = dsr_from_returns(dev_returns, trial_sharpes)
    metrics["develop.psr_against_zero"] = round(psr_from_returns(dev_returns, 0.0), 4)
    metrics["develop.dsr_at_2_trials"] = round(dsr_value, 4)
    metrics["develop.trial_sharpes_daily"] = ", ".join(f"{s:.5f}" for s in trial_sharpes)

    bench_dev = stats["develop.benchmark"]
    conditions = {
        "develop.sharpe_above_benchmark": stats["develop.mix"]["sharpe"] > bench_dev["sharpe"],
        "validate.sharpe_above_benchmark": stats["validate.mix"]["sharpe"]
        > stats["validate.benchmark"]["sharpe"],
        "develop.drawdown_no_worse_than_benchmark": stats["develop.mix"]["max_drawdown"]
        <= bench_dev["max_drawdown"],
        "develop.return_above_cash_proxy": stats["develop.mix"]["annual_return"]
        > fr.annual_return([cash_daily] * len(dev)),
        "stress.shifted_rebalance_keeps_sign": sh_shifted > bench_dev["sharpe"],
        "stress.higher_slippage_keeps_sign": sh_slipped > bench_dev["sharpe"],
        "develop.dsr_at_least_0.95": dsr_value >= DSR_LIMIT,
    }
    metrics.update(conditions)
    metrics["passes_all_failure_conditions"] = all(conditions.values())
    return ExperimentResult(metrics=metrics, trade_count=sum(1 for i in dev if sim.turnover[i] > 0))
