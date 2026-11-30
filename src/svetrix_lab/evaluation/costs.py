"""Cost scenarios. A scenario prices one fill; the sweep applies it to every fill of a trade.

The statutory and brokerage model (ADR-012) arrives later as the ``base`` function. Until then
the flat basis-point scenarios and the recorded half-spread scenarios stand alone.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from svetrix_lab.evaluation.records import EvaluationError, Fill

CostFn = Callable[[Fill], int]


@dataclass(frozen=True)
class Scenario:
    name: str
    cost: CostFn
    needs_spread: bool


def flat_bps(bps: int) -> Scenario:
    """Charge ``bps`` basis points of the premium traded on every fill, rounded half up."""
    if isinstance(bps, bool) or not isinstance(bps, int) or bps < 0:
        raise EvaluationError("flat bps must be a non-negative integer")

    def cost(fill: Fill) -> int:
        return (fill.value_paise * bps * 2 + 10_000) // 20_000

    return Scenario(f"flat_{bps}bps", cost, needs_spread=False)


def recorded_spread(percent: int = 100, base: CostFn | None = None) -> Scenario:
    """Charge the recorded half-spread of each fill, scaled by ``percent`` (120 is 20% worse).

    A fill's own ``fee_paise`` (statutory charges and brokerage from the cost model) is added, and
    ``base`` adds anything further. The flat basis-point scenarios ignore ``fee_paise``, because a
    flat level stands for the whole cost. A fill with no recorded spread
    cannot be priced here, and the sweep reports the scenario as unavailable.
    """
    if isinstance(percent, bool) or not isinstance(percent, int) or percent < 0:
        raise EvaluationError("spread percent must be a non-negative integer")

    def cost(fill: Fill) -> int:
        if fill.half_spread_paise is None:
            raise EvaluationError("fill has no recorded half-spread")
        spread = (fill.half_spread_paise * percent * 2 + 100) // 200
        return spread + fill.fee_paise + (base(fill) if base else 0)

    name = "recorded_spread" if percent == 100 else f"recorded_spread_{percent}pct"
    return Scenario(name, cost, needs_spread=True)


def default_scenarios(
    flat: tuple[int, ...] = (0, 10, 20, 50), stress_percent: int = 120, base: CostFn | None = None
) -> list[Scenario]:
    """The sweep named in the research agenda: flat levels, the observed spread and a stress."""
    return [
        *(flat_bps(b) for b in flat),
        recorded_spread(100, base),
        recorded_spread(stress_percent, base),
    ]
