"""Trade records the harness reads. One record per candidate entry day for one structure."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

from svetrix_core.common.errors import SvetrixError

_SIDES = {"buy", "sell"}


class EvaluationError(SvetrixError):
    """An evaluation input is malformed or cannot be judged."""


def _int(value: Any, what: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise EvaluationError(f"{what} must be an integer number of paise")
    if minimum is not None and value < minimum:
        raise EvaluationError(f"{what} must be at least {minimum}")
    return value


@dataclass(frozen=True)
class Fill:
    """One executed order. ``value_paise`` is the premium traded, the spread is in paise."""

    side: str
    value_paise: int
    half_spread_paise: int | None
    fee_paise: int = 0  # statutory charges and brokerage for this order, from the cost model


@dataclass(frozen=True)
class Record:
    """A candidate entry day. ``strategy`` marks days taken, ``rule`` the baseline rule's days."""

    day: date
    gross_pnl_paise: int
    fills: tuple[Fill, ...]
    strategy: bool
    rule: bool


def parse_fill(raw: Any) -> Fill:
    if not isinstance(raw, dict) or set(raw) - {
        "side",
        "value_paise",
        "half_spread_paise",
        "fee_paise",
    }:
        raise EvaluationError(
            "a fill is a mapping of side, value_paise, half_spread_paise and optional fee_paise"
        )
    if raw.get("side") not in _SIDES:
        raise EvaluationError("fill side must be buy or sell")
    spread = raw.get("half_spread_paise")
    if spread is not None:
        spread = _int(spread, "fill half_spread_paise", minimum=0)
    fee = _int(raw.get("fee_paise", 0), "fill fee_paise", minimum=0)
    return Fill(
        raw["side"], _int(raw.get("value_paise"), "fill value_paise", minimum=0), spread, fee
    )


def parse_record(raw: Any) -> Record:
    keys = {"day", "gross_pnl_paise", "fills", "strategy", "rule"}
    if (
        not isinstance(raw, dict)
        or set(raw) - keys
        or not {"day", "gross_pnl_paise", "fills"} <= set(raw)
    ):
        raise EvaluationError(
            "a record needs day, gross_pnl_paise, fills (strategy and rule optional)"
        )
    try:
        day = date.fromisoformat(str(raw["day"]))
    except ValueError as exc:
        raise EvaluationError(f"bad record day {raw['day']!r}") from exc
    fills = raw["fills"]
    if not isinstance(fills, list) or not fills:
        raise EvaluationError(f"record {day} needs at least one fill")
    flags = {}
    for key in ("strategy", "rule"):
        flags[key] = raw.get(key, False)
        if not isinstance(flags[key], bool):
            raise EvaluationError(f"record {key} must be true or false")
    return Record(
        day=day,
        gross_pnl_paise=_int(raw["gross_pnl_paise"], "record gross_pnl_paise"),
        fills=tuple(parse_fill(f) for f in fills),
        strategy=flags["strategy"],
        rule=flags["rule"],
    )


def parse_records(raw: Any) -> list[Record]:
    """Parse and order records. Days must be unique, because controls pair strategies by day."""
    if not isinstance(raw, list) or not raw:
        raise EvaluationError("records must be a non-empty list")
    records = sorted((parse_record(r) for r in raw), key=lambda r: r.day)
    days = [r.day for r in records]
    if len(set(days)) != len(days):
        raise EvaluationError("two records share a day; one record per candidate day")
    return records
