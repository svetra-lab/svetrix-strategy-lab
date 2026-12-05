"""H-022: the 15 least volatile of the 200 most traded NSE shares, twice a year.

Everything here follows ``hypotheses/H-022.yaml``, which was merged before this code was written.
The universe, snapshot, execution, costs and comparators are those of H-021 and are imported from
``stock_momentum`` unchanged. Only the ranking and the gate differ. There are no tunable
parameters. Choices the text leaves to the code:

* Volatility is the sample standard deviation of log returns between consecutive priced sessions
  from 251 sessions before the decision to the decision, as in H-021's score. A name with no
  variation at all is not ranked.
* Turnover is the value bought and sold over the whole run divided by the average portfolio value.
"""

from __future__ import annotations

import math
import statistics
from pathlib import Path
from typing import Any

from svetrix_core.stats.overfitting import psr_from_returns, sharpe_moments

from svetrix_lab import factor_rotation as fr
from svetrix_lab import stock_momentum as sm
from svetrix_lab.vix_premium import DEVELOP, VALIDATE

CASH_RATE = 0.06


def ranking(panel: sm.Panel, i: int, names: list[str]) -> list[str]:
    """Names from the least volatile to the most."""
    sigma = {name: sm._volatility(panel.adj[name], i) for name in names}
    return sorted((n for n in sigma if sigma[n] > 0), key=lambda n: (sigma[n], n))


def decisions(panel: sm.Panel) -> dict[int, tuple[list[str], list[str]]]:
    out = {}
    for i in sorted(panel.members):
        names = sm.universe(panel, i)
        out[i] = (names, ranking(panel, i, names))
    return out


def excess(returns: list[float]) -> list[float]:
    daily = (1 + CASH_RATE) ** (1 / fr.YEAR) - 1
    return [r - daily for r in returns]


def conditions(
    strategy: dict[str, dict[str, float]],
    nifty: dict[str, dict[str, float]],
    equal_sharpe: float,
    shifted_sharpe: float,
    slipped_sharpe: float,
) -> dict[str, bool]:
    """The registered failure conditions, each True when it is met."""
    bar = nifty["develop"]["sharpe"]
    return {
        "develop.sharpe_above_nifty": strategy["develop"]["sharpe"] > bar,
        "develop.sharpe_above_equal_weight": strategy["develop"]["sharpe"] > equal_sharpe,
        "validate.sharpe_above_nifty": strategy["validate"]["sharpe"] > nifty["validate"]["sharpe"],
        "develop.drawdown_below_nifty": strategy["develop"]["max_drawdown"]
        < nifty["develop"]["max_drawdown"],
        "stress.shifted_execution_keeps_sign": shifted_sharpe > bar,
        "stress.higher_slippage_keeps_sign": slipped_sharpe > bar,
    }


def preflight(params: dict[str, Any], seed: int, snapshot: Path) -> list[str]:
    """Structure only, as for H-021."""
    problems = ["low_volatility takes no params: the rule is fixed"] if params else []
    return problems + sm.preflight({}, seed, snapshot)


def _stats(series: list[float]) -> dict[str, float]:
    return {
        "sharpe": fr.sharpe(excess(series)),
        "sharpe_zero_rate": fr.sharpe(series),
        "annual_return": fr.annual_return(series),
        "max_drawdown": fr.max_drawdown(series),
    }


def run(params: dict[str, Any], seed: int, snapshot: Path):
    from svetrix_lab.experiments import ExperimentResult

    if params:
        raise sm.StockMomentumError("low_volatility takes no params: the rule is fixed")
    panel = sm.read_inputs(snapshot)
    plan = decisions(panel)
    windows = {
        "develop": fr.window_slice(panel.dates, DEVELOP),
        "validate": fr.window_slice(panel.dates, VALIDATE),
    }
    base = sm.simulate(panel, plan)
    nifty = [0.0, *[b / a - 1 for a, b in zip(panel.nifty, panel.nifty[1:], strict=False)]]
    series = {
        "strategy": base.returns,
        "nifty": nifty,
        "equal_weight": sm.equal_weight_returns(panel, plan),
    }

    metrics: dict[str, Any] = {
        "names": sm.NAMES,
        "cash_rate_percent": 100 * CASH_RATE,
        "costs_are_assumed": True,
        "taxes_modelled": False,
        "strategy_and_equal_weight_exclude_dividends": True,
        "rebalances": len(plan),
        "smallest_universe": min((len(v[0]) for v in plan.values()), default=0),
        "charges_rupees": round(base.charges, 2),
        "turnover_percent": round(100 * base.traded / statistics.fmean(base.values), 1),
        "names_that_stopped_trading_while_held": base.stopped_names,
    }
    stats: dict[str, dict[str, dict[str, float]]] = {who: {} for who in series}
    for window, idx in windows.items():
        for who, returns in series.items():
            s = _stats([returns[i] for i in idx])
            stats[who][window] = s
            metrics[f"{window}.{who}.sharpe"] = round(s["sharpe"], 4)
            metrics[f"{window}.{who}.sharpe_zero_rate"] = round(s["sharpe_zero_rate"], 4)
            metrics[f"{window}.{who}.annual_return_percent"] = round(100 * s["annual_return"], 2)
            metrics[f"{window}.{who}.max_drawdown_percent"] = round(100 * s["max_drawdown"], 2)
        metrics[f"{window}.n_days"] = len(idx)
        metrics[f"{window}.average_holdings"] = round(
            statistics.fmean(base.holdings[i] for i in idx), 1
        )
    for year in sorted({d.year for d in panel.dates if d.year >= 2021}):
        idx = [i for i, d in enumerate(panel.dates) if d.year == year]
        for who, returns in series.items():
            total = math.prod(1 + returns[i] for i in idx) - 1
            metrics[f"year.{year}.{who}_percent"] = round(100 * total, 2)

    dev = windows["develop"]

    def develop_sharpe(**stress: Any) -> float:
        returns = sm.simulate(panel, plan, **stress).returns
        return fr.sharpe(excess([returns[i] for i in dev]))

    shifted = develop_sharpe(shift=1)
    slipped = develop_sharpe(slippage=sm.STRESS_SLIPPAGE)
    metrics["develop.shifted_execution.sharpe"] = round(shifted, 4)
    metrics["develop.higher_slippage.sharpe"] = round(slipped, 4)
    metrics["develop.total_loss_for_stopped.sharpe"] = round(develop_sharpe(haircut=1.0), 4)
    metrics["develop.psr_against_nifty"] = round(
        psr_from_returns(
            excess([series["strategy"][i] for i in dev]),
            sharpe_moments(excess([nifty[i] for i in dev]))[0],
        ),
        4,
    )

    passed = conditions(
        stats["strategy"],
        stats["nifty"],
        stats["equal_weight"]["develop"]["sharpe"],
        shifted,
        slipped,
    )
    metrics.update(passed)
    metrics["passes_all_failure_conditions"] = all(passed.values())
    return ExperimentResult(metrics=metrics, trade_count=len(plan))
