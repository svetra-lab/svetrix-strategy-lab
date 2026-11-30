"""Independent recomputation of reported metrics and veto checks.

These catch the failures seen in the literature: costs applied to one arm only, Sharpe annualised
with the wrong factor, and a filter that quietly does nothing.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class Metrics:
    n: int
    mean_paise: float
    median_paise: float
    hit_rate: float
    total_paise: int
    max_drawdown_paise: int
    periods_per_year: float | None
    sharpe: float | None

    def as_mapping(self) -> dict[str, object]:
        return dict(self.__dict__)


def periods_per_year(days: list[date]) -> float | None:
    """Observations per year from the real spacing: (n - 1) intervals over the calendar span."""
    if len(days) < 3:
        return None
    span = (days[-1] - days[0]).days
    if span <= 0:
        return None
    return (len(days) - 1) / (span / 365.25)


def recompute_metrics(days: list[date], pnls: list[int]) -> Metrics:
    """Metrics from the per-trade series, ordered by day. Sharpe is per-trade mean over its
    standard deviation, scaled by the square root of observations per year."""
    if len(days) != len(pnls) or not pnls:
        raise ValueError("days and pnls must be the same non-zero length")
    peak = cum = worst = 0
    for p in pnls:
        cum += p
        peak = max(peak, cum)
        worst = max(worst, peak - cum)
    ppy = periods_per_year(days)
    sharpe = None
    if ppy is not None and len(pnls) > 1:
        sd = statistics.stdev(pnls)
        if sd > 0:
            sharpe = statistics.fmean(pnls) / sd * math.sqrt(ppy)
    return Metrics(
        n=len(pnls),
        mean_paise=statistics.fmean(pnls),
        median_paise=float(statistics.median(pnls)),
        hit_rate=sum(1 for p in pnls if p > 0) / len(pnls),
        total_paise=sum(pnls),
        max_drawdown_paise=worst,
        periods_per_year=ppy,
        sharpe=sharpe,
    )


def compare_reported(
    reported: dict[str, float], recomputed: Metrics, *, rel_tol: float = 0.01
) -> list[str]:
    """Names of reported metrics that differ from the recomputed value by more than rel_tol."""
    actual = recomputed.as_mapping()
    bad = []
    for key, value in reported.items():
        if key not in actual or actual[key] is None:
            bad.append(f"{key}: cannot be recomputed")
        elif not math.isclose(float(actual[key]), float(value), rel_tol=rel_tol, abs_tol=1e-9):
            bad.append(f"{key}: reported {value}, recomputed {actual[key]}")
    return bad


def check_costs_applied(gross_total: int, net_total: int, n_fills: int) -> str | None:
    """A strategy with fills must have a net result different from its gross result."""
    if n_fills > 0 and net_total == gross_total:
        return "costs not applied: net equals gross although fills exist"
    return None


def check_filter_effective(taken_days: set[date], candidate_days: set[date]) -> str | None:
    """A filter that selects every candidate day, or none, is a no-op or an empty result."""
    if not taken_days:
        return "filter selects no days"
    if taken_days == candidate_days:
        return "filter is a no-op: it takes every candidate day"
    return None
