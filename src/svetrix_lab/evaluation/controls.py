"""Baselines and controls. Each is judged on the same net results as the strategy.

Every record is a candidate entry day. The strategy's series is its net result on the days it
took and zero on the others, so a filter is credited only for the days it chose to skip.
"""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass

from svetrix_lab.evaluation.records import EvaluationError


@dataclass(frozen=True)
class RandomEntry:
    applicable: bool
    observed_mean: float
    null_mean: float | None
    null_low: float | None
    null_high: float | None
    p_value: float | None  # share of random draws at least as good, with the +1 correction

    def as_mapping(self) -> dict[str, object]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class Interval:
    versus: str
    mean_difference: float
    low: float
    high: float

    @property
    def excludes_zero_above(self) -> bool:
        return self.low > 0

    def as_mapping(self) -> dict[str, object]:
        return {**self.__dict__, "excludes_zero_above": self.excludes_zero_above}


def _percentile(sorted_values: list[float], q: float) -> float:
    pos = q * (len(sorted_values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def random_entry_control(
    net_by_day: list[int], taken: list[bool], *, n_draws: int, seed: int
) -> RandomEntry:
    """Draw as many random days as the strategy took, many times, and compare the means.

    Not applicable when the strategy took every day, because then no choice was made.
    """
    if len(net_by_day) != len(taken) or not net_by_day:
        raise EvaluationError("net results and taken flags must be the same non-zero length")
    k = sum(taken)
    if k == 0:
        raise EvaluationError("the strategy took no days")
    observed = statistics.fmean(n for n, t in zip(net_by_day, taken, strict=True) if t)
    if k == len(net_by_day):
        return RandomEntry(False, observed, None, None, None, None)
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.sample(net_by_day, k)) for _ in range(n_draws))
    at_least = sum(1 for m in means if m >= observed)
    return RandomEntry(
        True,
        observed,
        statistics.fmean(means),
        _percentile(means, 0.025),
        _percentile(means, 0.975),
        (1 + at_least) / (n_draws + 1),
    )


def paired_block_bootstrap(
    strategy: list[float], baseline: list[float], versus: str, *, block: int, n_boot: int, seed: int
) -> Interval:
    """95% interval for the mean of (strategy minus baseline) using a circular block bootstrap.

    Blocks keep the day-to-day dependence in the series, which a plain bootstrap would destroy.
    """
    if len(strategy) != len(baseline) or not strategy:
        raise EvaluationError("strategy and baseline series must be the same non-zero length")
    if block < 1:
        raise EvaluationError("block length must be at least 1")
    diffs = [s - b for s, b in zip(strategy, baseline, strict=True)]
    n = len(diffs)
    block = min(block, n)
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        total = 0.0
        count = 0
        while count < n:
            start = rng.randrange(n)
            take = min(block, n - count)
            total += sum(diffs[(start + i) % n] for i in range(take))
            count += take
        means.append(total / n)
    means.sort()
    return Interval(
        versus, statistics.fmean(diffs), _percentile(means, 0.025), _percentile(means, 0.975)
    )
