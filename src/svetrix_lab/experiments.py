"""The closed set of experiments a config may name. Configs choose from this table by name."""

from __future__ import annotations

import random
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from svetrix_core.common.errors import SvetrixError


class ExperimentError(SvetrixError):
    """An experiment name is unknown or its inputs are invalid."""


@dataclass(frozen=True)
class ExperimentResult:
    metrics: dict[str, Any]
    trade_count: int


def trivial_mean(params: dict[str, Any], seed: int, snapshot: Path) -> ExperimentResult:
    """Smoke-test experiment: the mean of numbers in a snapshot, plus a seeded bootstrap.

    It exists to prove the manifest and reproduce machinery end to end. It is not a strategy and
    makes no trading claim.
    """
    unknown = set(params) - {"bootstrap"}
    if unknown:
        raise ExperimentError(f"trivial_mean: unknown params {sorted(unknown)}")
    n_boot = params.get("bootstrap", 200)
    if isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot < 1:
        raise ExperimentError("trivial_mean: bootstrap must be a positive integer")
    source = snapshot / "values.txt"
    try:
        values = [float(token) for token in source.read_text(encoding="utf-8").split()]
    except (OSError, ValueError) as exc:
        raise ExperimentError(f"trivial_mean: cannot read numbers from {source}: {exc}") from exc
    if not values:
        raise ExperimentError("trivial_mean: the snapshot holds no numbers")
    rng = random.Random(seed)
    boots = [statistics.fmean(rng.choices(values, k=len(values))) for _ in range(n_boot)]
    metrics = {
        "mean": statistics.fmean(values),
        "bootstrap_mean": statistics.fmean(boots),
        "bootstrap_stdev": statistics.pstdev(boots),
        "n_values": len(values),
    }
    return ExperimentResult(metrics=metrics, trade_count=len(values))


def _vix_variance_premium(params: dict[str, Any], seed: int, snapshot: Path) -> ExperimentResult:
    from svetrix_lab.vix_premium import run

    return run(params, seed, snapshot)


def _vix_average_premium(params: dict[str, Any], seed: int, snapshot: Path) -> ExperimentResult:
    from svetrix_lab.vix_average_premium import run

    return run(params, seed, snapshot)


def _weekly_iron_condor(params: dict[str, Any], seed: int, snapshot: Path) -> ExperimentResult:
    from svetrix_lab.weekly_condor import run

    return run(params, seed, snapshot)


def _weekly_iron_condor_preflight(params: dict[str, Any], seed: int, snapshot: Path) -> list[str]:
    from svetrix_lab.weekly_condor import preflight

    return preflight(params, seed, snapshot)


def _expiry_day_structures(params: dict[str, Any], seed: int, snapshot: Path) -> ExperimentResult:
    from svetrix_lab.expiry_day import run

    return run(params, seed, snapshot)


def _expiry_day_structures_preflight(
    params: dict[str, Any], seed: int, snapshot: Path
) -> list[str]:
    from svetrix_lab.expiry_day import preflight

    return preflight(params, seed, snapshot)


def _overnight_intraday_butterfly(
    params: dict[str, Any], seed: int, snapshot: Path
) -> ExperimentResult:
    from svetrix_lab.overnight_intraday import run

    return run(params, seed, snapshot)


def _overnight_intraday_butterfly_preflight(
    params: dict[str, Any], seed: int, snapshot: Path
) -> list[str]:
    from svetrix_lab.overnight_intraday import preflight

    return preflight(params, seed, snapshot)


def _factor_rotation(params: dict[str, Any], seed: int, snapshot: Path) -> ExperimentResult:
    from svetrix_lab.factor_rotation import run

    return run(params, seed, snapshot)


def _factor_rotation_preflight(params: dict[str, Any], seed: int, snapshot: Path) -> list[str]:
    from svetrix_lab.factor_rotation import preflight

    return preflight(params, seed, snapshot)


def _technical_rules(params: dict[str, Any], seed: int, snapshot: Path) -> ExperimentResult:
    from svetrix_lab.technical_rules import run

    return run(params, seed, snapshot)


def _technical_rules_preflight(params: dict[str, Any], seed: int, snapshot: Path) -> list[str]:
    from svetrix_lab.technical_rules import preflight

    return preflight(params, seed, snapshot)


def _static_mix(params: dict[str, Any], seed: int, snapshot: Path) -> ExperimentResult:
    from svetrix_lab.static_mix import run

    return run(params, seed, snapshot)


def _static_mix_preflight(params: dict[str, Any], seed: int, snapshot: Path) -> list[str]:
    from svetrix_lab.static_mix import preflight

    return preflight(params, seed, snapshot)


def _stock_momentum(params: dict[str, Any], seed: int, snapshot: Path) -> ExperimentResult:
    from svetrix_lab.stock_momentum import run

    return run(params, seed, snapshot)


def _stock_momentum_preflight(params: dict[str, Any], seed: int, snapshot: Path) -> list[str]:
    from svetrix_lab.stock_momentum import preflight

    return preflight(params, seed, snapshot)


def _low_volatility(params: dict[str, Any], seed: int, snapshot: Path) -> ExperimentResult:
    from svetrix_lab.low_volatility import run

    return run(params, seed, snapshot)


def _low_volatility_preflight(params: dict[str, Any], seed: int, snapshot: Path) -> list[str]:
    from svetrix_lab.low_volatility import preflight

    return preflight(params, seed, snapshot)


EXPERIMENTS: dict[str, Callable[[dict[str, Any], int, Path], ExperimentResult]] = {
    "trivial_mean": trivial_mean,
    "vix_variance_premium": _vix_variance_premium,
    "vix_average_premium": _vix_average_premium,
    "weekly_iron_condor": _weekly_iron_condor,
    "expiry_day_structures": _expiry_day_structures,
    "overnight_intraday_butterfly": _overnight_intraday_butterfly,
    "factor_rotation": _factor_rotation,
    "technical_rules": _technical_rules,
    "static_mix": _static_mix,
    "stock_momentum": _stock_momentum,
    "low_volatility": _low_volatility,
}

# Optional checks that find a problem without computing any result and without counting a trial.
PREFLIGHTS: dict[str, Callable[[dict[str, Any], int, Path], list[str]]] = {
    "weekly_iron_condor": _weekly_iron_condor_preflight,
    "expiry_day_structures": _expiry_day_structures_preflight,
    "overnight_intraday_butterfly": _overnight_intraday_butterfly_preflight,
    "factor_rotation": _factor_rotation_preflight,
    "technical_rules": _technical_rules_preflight,
    "static_mix": _static_mix_preflight,
    "stock_momentum": _stock_momentum_preflight,
    "low_volatility": _low_volatility_preflight,
}


def get_experiment(name: str) -> Callable[[dict[str, Any], int, Path], ExperimentResult]:
    try:
        return EXPERIMENTS[name]
    except KeyError:
        raise ExperimentError(
            f"unknown experiment {name!r}; known: {sorted(EXPERIMENTS)}"
        ) from None
