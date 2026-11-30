"""H-001: on average, does India VIX squared exceed the realised variance of the next 21 trading
days? Descriptive. It is not a trading result and not a profit claim: variance points are not
rupees after costs, margin and exits.

Fixed by ``hypotheses/H-001.yaml`` and the data-handling rules in the documentation vault:

* Reuses the H-012 guards: no row after 2025-12-31 is read, a decision belongs to a window only if
  its whole forward window ends inside it (the purge), and a day with no clean VIX close is skipped,
  never filled.
* Gap = VIX squared minus 252 over 21 times the sum of the next 21 squared daily log returns, times
  10,000, so both sides are in percent squared. 21 trading days matches VIX's 30-day horizon.
* Pass: develop interval lower end above zero, mean positive in at least 4 of 5 develop calendar
  years, and validation mean above zero. Every metric is a number, text or true/false, because the
  run manifest accepts nothing else. A statistic that does not exist is the text ``undefined``.
"""

from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from svetrix_lab.vix_premium import (
    DEVELOP,
    UNDEFINED,
    VALIDATE,
    YEAR,
    VixPremiumError,
    read_inputs,
)

HORIZON = 21
YEARS = (2021, 2022, 2023, 2024, 2025)
MIN_YEARS_POSITIVE = 4
_PARAMS = {"block", "n_boot", "tail_share"}


@dataclass(frozen=True)
class Observation:
    day: date
    gap: float  # VIX squared minus forward realised variance, percent squared
    vol_gap: float  # VIX minus forward realised volatility, volatility points


def build_observations(
    dates: list[date], closes: list[float], vix: dict[date, float]
) -> tuple[list[Observation], list[date]]:
    """One observation per decision day, with the end date of its forward window for the purge."""
    ret = [math.nan] + [math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes))]
    out: list[Observation] = []
    ends: list[date] = []
    for i in range(1, len(dates) - HORIZON):
        if dates[i] not in vix:
            continue
        ss = sum(r * r for r in ret[i + 1 : i + 1 + HORIZON])
        rv = YEAR / HORIZON * ss * 10_000.0
        rvol = 100.0 * math.sqrt(YEAR / HORIZON * ss)
        v = vix[dates[i]]
        out.append(Observation(dates[i], v * v - rv, v - rvol))
        ends.append(dates[i + HORIZON])
    return out, ends


def in_window(
    obs: list[Observation], ends: list[date], window: tuple[date, date]
) -> list[Observation]:
    lo, hi = window
    return [o for o, e in zip(obs, ends, strict=True) if lo <= o.day and e <= hi]


def bootstrap_mean(
    values: list[float], *, block: int, n_boot: int, seed: int
) -> tuple[float, float]:
    """95% interval for the mean from circular blocks of consecutive decision days."""
    n = len(values)
    if n < 2 * block:
        raise VixPremiumError(f"only {n} decisions; the bootstrap needs at least {2 * block}")
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_boot):
        total, taken = 0.0, 0
        while taken < n:
            start = rng.randrange(n)
            k = min(block, n - taken)
            total += sum(values[(start + j) % n] for j in range(k))
            taken += k
        means.append(total / n)
    means.sort()
    return means[int(0.025 * (n_boot - 1))], means[int(0.975 * (n_boot - 1))]


def summarise(obs: list[Observation], p: dict[str, Any], seed: int) -> dict[str, Any]:
    gaps = sorted(o.gap for o in obs)
    low, high = bootstrap_mean(
        [o.gap for o in obs], block=p["block"], n_boot=p["n_boot"], seed=seed
    )
    k = max(1, int(p["tail_share"] * len(gaps)))
    return {
        "n": len(obs),
        "mean": round(statistics.fmean(gaps), 6),
        "median": round(statistics.median(gaps), 6),
        "ci_low": round(low, 6),
        "ci_high": round(high, 6),
        "share_negative": round(sum(1 for g in gaps if g < 0) / len(gaps), 6),
        "left_tail_mean": round(statistics.fmean(gaps[:k]), 6),
        "mean_vol_gap": round(statistics.fmean(o.vol_gap for o in obs), 6),
    }


def verdict(develop_ci_low: float, years_positive: int, validate_mean: float) -> dict[str, bool]:
    """The three registered conditions, each alone and then all together."""
    out = {
        "develop.ci_low_above_zero": develop_ci_low > 0,
        "develop.enough_years_positive": years_positive >= MIN_YEARS_POSITIVE,
        "validate.mean_above_zero": validate_mean > 0,
    }
    out["passes_all_failure_conditions"] = all(out.values())
    return out


def run(params: dict[str, Any], seed: int, snapshot: Path):
    from svetrix_lab.experiments import ExperimentResult

    unknown = set(params) - _PARAMS
    if unknown:
        raise VixPremiumError(f"vix_average_premium: unknown params {sorted(unknown)}")
    p = {"block": HORIZON, "n_boot": 2000, "tail_share": 0.05, **params}
    for key in ("block", "n_boot"):
        if isinstance(p[key], bool) or not isinstance(p[key], int) or p[key] < 1:
            raise VixPremiumError(f"params.{key} must be a positive integer")
    if not isinstance(p["tail_share"], int | float) or not 0 < p["tail_share"] < 0.5:
        raise VixPremiumError("params.tail_share must be between 0 and 0.5")

    dates, closes, vix = read_inputs(snapshot)
    obs, ends = build_observations(dates, closes, vix)
    dev = in_window(obs, ends, DEVELOP)
    val = in_window(obs, ends, VALIDATE)
    if len(dev) < 1000:
        raise VixPremiumError(f"only {len(dev)} develop decisions; the hypothesis needs 1000")

    metrics: dict[str, Any] = {}
    for window, rows in (("develop", dev), ("validate", val)):
        metrics.update({f"{window}.{k}": v for k, v in summarise(rows, p, seed).items()})
    positive_years = 0
    for year in YEARS:
        rows = [o.gap for o in dev if o.day.year == year]
        metrics[f"develop.year_{year}_n"] = len(rows)
        metrics[f"develop.year_{year}_mean"] = (
            round(statistics.fmean(rows), 6) if rows else UNDEFINED
        )
        positive_years += 1 if rows and statistics.fmean(rows) > 0 else 0
    metrics["develop.years_positive"] = positive_years
    metrics.update(verdict(metrics["develop.ci_low"], positive_years, metrics["validate.mean"]))
    return ExperimentResult(metrics=metrics, trade_count=len(dev) + len(val))
