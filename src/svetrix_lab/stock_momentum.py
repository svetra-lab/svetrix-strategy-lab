"""H-021: twice-yearly momentum on the 200 most traded NSE shares, as they stood.

Everything here follows ``hypotheses/H-021.yaml``, which was merged before this code was written.
There are no tunable parameters. Choices the text leaves to the code:

* "The last 125 and 251 sessions" are measured from the close that many sessions before the
  decision close; if a name has no price then, the next one within 5 sessions is used.
* A day without a price counts as zero traded value in the liquidity median.
* The equal-weight comparator holds the same universe, re-equalised at each execution, with no
  costs and prices only, which counts against the strategy. The Nifty comparator is its total
  return, held, with no costs.
* A position's value is its cost times the change in the adjusted price, so a split or bonus
  needs no share bookkeeping. Whole shares are bought at the unadjusted price.
"""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
from svetrix_core.common.errors import SvetrixError
from svetrix_core.stats.overfitting import psr_from_returns, sharpe_moments

from svetrix_lab import factor_rotation as fr
from svetrix_lab.vix_premium import DEVELOP, LAST_ALLOWED, VALIDATE

CAPITAL = 100_000.0
UNIVERSE = 200
NAMES = 15
KEEP_RANK = 23
SHORT_LOOKBACK, LONG_LOOKBACK = 125, 251
MIN_HISTORY = 200
SLIPPAGE = 0.0010
STRESS_SLIPPAGE = 0.0020
STALE_SESSIONS = 20
HAIRCUT = 0.25
MAX_DRAWDOWN_LIMIT = 0.25
CASH_FOR_REPORT = 0.06
REBALANCE_MONTHS = (6, 12)
GATE_YEARS = (2021, 2022, 2023, 2024)


class StockMomentumError(SvetrixError):
    """The H-021 inputs are invalid."""


def charges(side: str, value: float) -> float:
    brokerage = max(5.0, min(20.0, value * 0.001))
    exchange, sebi = value * 0.0000307, value * 0.000001
    depository = 20.0 if side == "sell" else 0.0
    stamp = value * 0.00015 if side == "buy" else 0.0
    taxed = brokerage + exchange + sebi + depository
    return brokerage + exchange + sebi + depository + 0.18 * taxed + stamp + value * 0.001


@dataclass
class Panel:
    dates: list[date]  # the session calendar
    adj: dict[str, dict[int, float]]  # company -> session index -> adjusted close
    close: dict[str, dict[int, float]]
    value: dict[str, dict[int, float]]
    members: dict[int, list[str]]  # decision session index -> candidate companies
    jumps: dict[str, list[int]]
    nifty: list[float]


def read_inputs(snapshot: Path) -> Panel:
    try:
        meta = json.loads((snapshot / "SNAPSHOT.json").read_text(encoding="utf-8"))
        members_raw = json.loads((snapshot / "members.json").read_text(encoding="utf-8"))
        flags = json.loads((snapshot / "flags.json").read_text(encoding="utf-8"))
        frame = pl.read_parquet(snapshot / "panel.parquet")
        tri = pl.read_parquet(snapshot / "nifty50-tri.parquet").sort("date")
        cut = date.fromisoformat(meta["cut_off"])
    except (OSError, KeyError, ValueError, pl.exceptions.PolarsError) as exc:
        raise StockMomentumError(f"cannot read the snapshot at {snapshot}: {exc}") from exc
    dates = tri["date"].to_list()
    if cut > LAST_ALLOWED or not dates or dates[-1] > LAST_ALLOWED:
        raise StockMomentumError(f"snapshot holds data after {LAST_ALLOWED}: hold-out")
    index = {d: i for i, d in enumerate(dates)}
    adj: dict[str, dict[int, float]] = {}
    close: dict[str, dict[int, float]] = {}
    value: dict[str, dict[int, float]] = {}
    for company, day, a, c, v in frame.iter_rows():
        i = index.get(day)
        if i is None:
            continue
        adj.setdefault(company, {})[i] = a
        close.setdefault(company, {})[i] = c
        value.setdefault(company, {})[i] = v
    members = {}
    for day, names in members_raw.items():
        d = date.fromisoformat(day)
        if d not in index:
            raise StockMomentumError(f"rebalance date {d} is not a session")
        members[index[d]] = names
    jumps = {
        k: sorted(index[date.fromisoformat(d)] for d, _ in v if date.fromisoformat(d) in index)
        for k, v in flags["unexplained"].items()
    }
    return Panel(dates, adj, close, value, members, jumps, tri["tri"].to_list())


def universe(panel: Panel, i: int) -> list[str]:
    """The most traded eligible candidates at decision session ``i``."""
    scored = []
    for name in panel.members.get(i, []):
        prices = panel.adj.get(name)
        if not prices or i not in prices:
            continue
        if sum(1 for j in range(i - LONG_LOOKBACK + 1, i + 1) if j in prices) < MIN_HISTORY:
            continue
        if (
            _anchor(prices, i - LONG_LOOKBACK) is None
            or _anchor(prices, i - SHORT_LOOKBACK) is None
        ):
            continue
        if any(i - LONG_LOOKBACK < j <= i for j in panel.jumps.get(name, [])):
            continue
        traded = panel.value[name]
        median = statistics.median(traded.get(j, 0.0) for j in range(i - SHORT_LOOKBACK + 1, i + 1))
        scored.append((-median, name))
    return [name for _, name in sorted(scored)[:UNIVERSE]]


def _anchor(prices: dict[int, float], at: int) -> float | None:
    for j in range(max(at, 0), max(at, 0) + 6):
        if j in prices:
            return prices[j]
    return None


def _volatility(prices: dict[int, float], i: int) -> float:
    days = [j for j in range(i - LONG_LOOKBACK, i + 1) if j in prices]
    returns = [math.log(prices[b] / prices[a]) for a, b in zip(days, days[1:], strict=False)]
    return statistics.stdev(returns) * math.sqrt(fr.YEAR) if len(returns) > 1 else 0.0


def _zscores(values: dict[str, float]) -> dict[str, float]:
    mean = statistics.fmean(values.values())
    sd = statistics.pstdev(values.values())
    return {k: (v - mean) / sd if sd > 0 else 0.0 for k, v in values.items()}


def ranking(panel: Panel, i: int, names: list[str]) -> list[str]:
    """Names from the highest momentum score to the lowest."""
    short, long = {}, {}
    for name in names:
        prices = panel.adj[name]
        sigma = _volatility(prices, i)
        if sigma <= 0:
            continue
        short[name] = (prices[i] / _anchor(prices, i - SHORT_LOOKBACK) - 1) / sigma
        long[name] = (prices[i] / _anchor(prices, i - LONG_LOOKBACK) - 1) / sigma
    if not short:
        return []
    z6, z12 = _zscores(short), _zscores(long)
    return sorted(short, key=lambda n: (-(0.5 * z6[n] + 0.5 * z12[n]), n))


def decisions(panel: Panel) -> dict[int, tuple[list[str], list[str]]]:
    """Per decision session: the universe and its ranking."""
    out = {}
    for i in sorted(panel.members):
        names = universe(panel, i)
        out[i] = (names, ranking(panel, i, names))
    return out


@dataclass
class Position:
    cost: float  # rupees paid for the shares, before charges
    entry_adj: float
    last_adj: float
    stale: int = 0

    @property
    def value(self) -> float:
        return self.cost * self.last_adj / self.entry_adj


@dataclass
class Result:
    returns: list[float]
    values: list[float]
    charges: float
    traded: float
    stopped_names: int
    holdings: list[int]


def simulate(
    panel: Panel,
    plan: dict[int, tuple[list[str], list[str]]],
    *,
    shift: int = 0,
    slippage: float = SLIPPAGE,
    haircut: float = HAIRCUT,
) -> Result:
    execute = {i + 1 + shift: v for i, v in plan.items() if i + 1 + shift < len(panel.dates)}
    cash = CAPITAL
    held: dict[str, Position] = {}
    paid = traded = 0.0
    stopped = 0
    returns, values, holdings = [], [], []
    previous = CAPITAL

    def sell(name: str, factor: float) -> None:
        nonlocal cash, paid, traded
        gross = held.pop(name).value * factor
        fee = charges("sell", gross) if gross > 0 else 0.0
        cash += max(gross - fee, 0.0)
        paid += fee
        traded += gross

    for i in range(len(panel.dates)):
        for name, position in list(held.items()):
            price = panel.adj[name].get(i)
            if price is None:
                position.stale += 1
                if position.stale >= STALE_SESSIONS:
                    sell(name, 1 - haircut)
                    stopped += 1
            else:
                position.last_adj, position.stale = price, 0
        if i in execute:
            _, ranked = execute[i]
            rank = {name: n + 1 for n, name in enumerate(ranked)}
            for name in [n for n in held if rank.get(n, 10**9) > KEEP_RANK]:
                sell(name, 1 - slippage)
            slots = NAMES - len(held)
            if slots > 0:
                allocation = cash / slots
                for name in ranked:
                    if slots == 0:
                        break
                    raw, price = panel.close[name].get(i), panel.adj[name].get(i)
                    if name in held or raw is None:
                        continue
                    unit = raw * (1 + slippage)
                    shares = int(allocation // unit)
                    while shares > 0 and shares * unit + charges("buy", shares * unit) > allocation:
                        shares -= 1
                    if shares == 0:
                        continue
                    spend = shares * unit
                    fee = charges("buy", spend)
                    cash -= spend + fee
                    paid += fee
                    traded += spend
                    # bought at the slipped price, marked at the close
                    held[name] = Position(shares * raw, price, price)
                    slots -= 1
        value = cash + sum(p.value for p in held.values())
        returns.append(value / previous - 1)
        values.append(value)
        holdings.append(len(held))
        previous = value
    return Result(returns, values, paid, traded, stopped, holdings)


def equal_weight_returns(panel: Panel, plan: dict[int, tuple[list[str], list[str]]]) -> list[float]:
    execute = {i + 1: v[0] for i, v in plan.items() if i + 1 < len(panel.dates)}
    held: dict[str, Position] = {}
    value = previous = 1.0
    out = []
    for i in range(len(panel.dates)):
        for position_name, position in held.items():
            price = panel.adj[position_name].get(i)
            if price is None:
                position.stale += 1
                if position.stale == STALE_SESSIONS:
                    position.cost *= 1 - HAIRCUT
            else:
                position.last_adj, position.stale = price, 0
        if held:
            value = sum(p.value for p in held.values())
        if i in execute:
            names = [n for n in execute[i] if i in panel.adj[n]]
            if names:
                share = value / len(names)
                held = {n: Position(share, panel.adj[n][i], panel.adj[n][i]) for n in names}
        out.append(value / previous - 1)
        previous = value
    return out


def preflight(params: dict[str, Any], seed: int, snapshot: Path) -> list[str]:
    """Structure only: no price change, ranking or portfolio value is computed."""
    problems: list[str] = []
    if params:
        problems.append("stock_momentum takes no params: the rule is fixed")
    try:
        panel = read_inputs(snapshot)
    except StockMomentumError as exc:
        return [*problems, str(exc)]
    wanted = [
        d
        for d in panel.dates
        if date(2020, 12, 1) <= d <= date(2025, 6, 30) and d.month in REBALANCE_MONTHS
    ]
    last = {(d.year, d.month): d for d in wanted}
    have = {panel.dates[i] for i in panel.members}
    missing = sorted(set(last.values()) - have)
    if missing:
        problems.append(f"no bhavcopy membership for {missing[0]} ({len(missing)} date(s))")
    for i in sorted(panel.members):
        size = len(universe(panel, i))
        if size < UNIVERSE:
            problems.append(f"only {size} eligible names on {panel.dates[i]}, need {UNIVERSE}")
    return problems


def _stats(series: list[float]) -> dict[str, float]:
    return {
        "sharpe": fr.sharpe(series),
        "annual_return": fr.annual_return(series),
        "max_drawdown": fr.max_drawdown(series),
    }


def run(params: dict[str, Any], seed: int, snapshot: Path):
    from svetrix_lab.experiments import ExperimentResult

    if params:
        raise StockMomentumError("stock_momentum takes no params: the rule is fixed")
    panel = read_inputs(snapshot)
    plan = decisions(panel)
    dev = fr.window_slice(panel.dates, DEVELOP)
    val = fr.window_slice(panel.dates, VALIDATE)
    base = simulate(panel, plan)
    nifty = [0.0, *[b / a - 1 for a, b in zip(panel.nifty, panel.nifty[1:], strict=False)]]
    equal = equal_weight_returns(panel, plan)

    metrics: dict[str, Any] = {
        "names": NAMES,
        "costs_are_assumed": True,
        "taxes_modelled": False,
        "strategy_and_equal_weight_exclude_dividends": True,
        "rebalances": len(plan),
        "smallest_universe": min((len(v[0]) for v in plan.values()), default=0),
        "charges_rupees": round(base.charges, 2),
        "names_that_stopped_trading_while_held": base.stopped_names,
    }
    stats: dict[str, dict[str, float]] = {}
    for window, idx in (("develop", dev), ("validate", val)):
        for who, series in (("strategy", base.returns), ("nifty", nifty), ("equal_weight", equal)):
            s = _stats([series[i] for i in idx])
            stats[f"{window}.{who}"] = s
            metrics[f"{window}.{who}.sharpe"] = round(s["sharpe"], 4)
            metrics[f"{window}.{who}.annual_return_percent"] = round(100 * s["annual_return"], 2)
            metrics[f"{window}.{who}.max_drawdown_percent"] = round(100 * s["max_drawdown"], 2)
        metrics[f"{window}.n_days"] = len(idx)
        metrics[f"{window}.average_holdings"] = round(
            statistics.fmean(base.holdings[i] for i in idx), 1
        )

    years_ahead = 0
    for year in sorted({d.year for d in panel.dates if d.year >= 2021}):
        idx = [i for i, d in enumerate(panel.dates) if d.year == year]
        mine = math.prod(1 + base.returns[i] for i in idx) - 1
        index_return = math.prod(1 + nifty[i] for i in idx) - 1
        metrics[f"year.{year}.strategy_percent"] = round(100 * mine, 2)
        metrics[f"year.{year}.nifty_percent"] = round(100 * index_return, 2)
        if year in GATE_YEARS and mine > index_return:
            years_ahead += 1
    metrics["develop.years_ahead_of_nifty"] = years_ahead

    shifted = simulate(panel, plan, shift=1).returns
    slipped = simulate(panel, plan, slippage=STRESS_SLIPPAGE).returns
    total_loss = simulate(panel, plan, haircut=1.0).returns
    sh_shifted = fr.sharpe([shifted[i] for i in dev])
    sh_slipped = fr.sharpe([slipped[i] for i in dev])
    cash = (1 + CASH_FOR_REPORT) ** (1 / fr.YEAR) - 1
    dev_returns = [base.returns[i] for i in dev]
    nifty_dev = [nifty[i] for i in dev]
    metrics["develop.shifted_execution.sharpe"] = round(sh_shifted, 4)
    metrics["develop.higher_slippage.sharpe"] = round(sh_slipped, 4)
    metrics["develop.total_loss_for_stopped.sharpe"] = round(
        fr.sharpe([total_loss[i] for i in dev]), 4
    )
    metrics["develop.sharpe_over_cash.strategy"] = round(
        fr.sharpe([r - cash for r in dev_returns]), 4
    )
    metrics["develop.sharpe_over_cash.nifty"] = round(fr.sharpe([r - cash for r in nifty_dev]), 4)
    metrics["develop.psr_against_nifty"] = round(
        psr_from_returns(dev_returns, sharpe_moments(nifty_dev)[0]), 4
    )

    nifty_sharpe = stats["develop.nifty"]["sharpe"]
    conditions = {
        "develop.sharpe_above_nifty": stats["develop.strategy"]["sharpe"] > nifty_sharpe,
        "develop.sharpe_above_equal_weight": stats["develop.strategy"]["sharpe"]
        > stats["develop.equal_weight"]["sharpe"],
        "validate.sharpe_above_nifty": stats["validate.strategy"]["sharpe"]
        > stats["validate.nifty"]["sharpe"],
        "develop.drawdown_within_limit": stats["develop.strategy"]["max_drawdown"]
        <= MAX_DRAWDOWN_LIMIT,
        "develop.ahead_in_enough_years": years_ahead >= 3,
        "stress.shifted_execution_keeps_sign": sh_shifted > nifty_sharpe,
        "stress.higher_slippage_keeps_sign": sh_slipped > nifty_sharpe,
    }
    metrics.update(conditions)
    metrics["passes_all_failure_conditions"] = all(conditions.values())
    return ExperimentResult(metrics=metrics, trade_count=len(plan))
