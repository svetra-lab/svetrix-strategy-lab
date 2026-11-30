"""Cost sweep: re-price the strategy's trades under each scenario and report the net result."""

from __future__ import annotations

import statistics
from dataclasses import dataclass

from svetrix_lab.evaluation.costs import Scenario
from svetrix_lab.evaluation.records import EvaluationError, Record


def net_pnl(record: Record, scenario: Scenario) -> int:
    """Gross result minus the scenario cost of every fill, in paise."""
    return record.gross_pnl_paise - sum(scenario.cost(f) for f in record.fills)


def spreads_recorded(record: Record) -> bool:
    return all(f.half_spread_paise is not None for f in record.fills)


@dataclass(frozen=True)
class ScenarioResult:
    name: str
    available: bool
    n: int
    mean_paise: float | None
    median_paise: float | None
    total_paise: int | None
    hit_rate: float | None
    positive: bool  # mean and median both above zero

    def as_mapping(self) -> dict[str, object]:
        return {
            "name": self.name,
            "available": self.available,
            "n": self.n,
            "mean_paise": self.mean_paise,
            "median_paise": self.median_paise,
            "total_paise": self.total_paise,
            "hit_rate": self.hit_rate,
            "positive": self.positive,
        }


def run_sweep(records: list[Record], scenarios: list[Scenario]) -> list[ScenarioResult]:
    """Price the records the strategy took. A scenario that needs spreads is unavailable if any
    fill lacks one, and an unavailable scenario never counts as a pass."""
    taken = [r for r in records if r.strategy]
    if not taken:
        raise EvaluationError("no record is marked as taken by the strategy")
    results = []
    for sc in scenarios:
        if sc.needs_spread and not all(spreads_recorded(r) for r in taken):
            results.append(
                ScenarioResult(sc.name, False, len(taken), None, None, None, None, False)
            )
            continue
        nets = [net_pnl(r, sc) for r in taken]
        mean = statistics.fmean(nets)
        median = statistics.median(nets)
        results.append(
            ScenarioResult(
                name=sc.name,
                available=True,
                n=len(nets),
                mean_paise=mean,
                median_paise=float(median),
                total_paise=sum(nets),
                hit_rate=sum(1 for x in nets if x > 0) / len(nets),
                positive=mean > 0 and median > 0,
            )
        )
    return results
