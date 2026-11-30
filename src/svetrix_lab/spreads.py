"""Measured bid-ask spread table by option price band (ADR-012, D-073).

Built from recorded order-book depth: the best bid and best ask of each instrument at each
snapshot, kept only when the book is sane (bid above zero, ask above bid). The half-spread is half
the gap, in index points per unit, grouped by the mid price of the option. For history before the
recorder existed the table is an **assumed spread**, and every report that uses it says so and also
shows 1.5 and 2 times.

A price band with fewer than ``MIN_OBS`` snapshots is too thin to trust. The rule, fixed here and
not tuned, is to borrow the nearest band with enough snapshots by band number, and where two bands
are equally near to take the wider one, because a wider spread is the conservative choice.
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
from svetrix_core.common.errors import SvetrixError

BAND_EDGES = (0.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0)  # option price in index points
MIN_OBS = 30
VERSION = 1


class SpreadError(SvetrixError):
    """The spread table cannot be built or used."""


def band_index(price: float) -> int:
    """The band a price belongs to. The last band is open-ended. Prices must be positive."""
    if not price > 0:
        raise SpreadError(f"option price must be positive, got {price}")
    idx = 0
    for k, edge in enumerate(BAND_EDGES):
        if price >= edge:
            idx = k
    return idx


def quotes_from_depth(depth_dir: str | Path) -> tuple[list[tuple[float, float]], list[str]]:
    """(mid, half_spread) pairs from every depth snapshot under a folder, and the session dates."""
    files = sorted(Path(depth_dir).glob("trade_date=*/*.parquet"))
    if not files:
        raise SpreadError(f"no depth files under {depth_dir}")
    frame = pl.concat([pl.read_parquet(f) for f in files])
    best = frame.filter(pl.col("level") == 1)
    bid = best.filter(pl.col("side") == "bid").select("instrument_key", "received_ts", bid="price")
    ask = best.filter(pl.col("side") == "ask").select("instrument_key", "received_ts", ask="price")
    both = bid.join(ask, on=["instrument_key", "received_ts"], how="inner")
    sane = both.filter((pl.col("bid") > 0) & (pl.col("ask") > pl.col("bid")))
    pairs = [
        ((b + a) / 2, (a - b) / 2)
        for b, a in zip(sane["bid"].to_list(), sane["ask"].to_list(), strict=True)
    ]
    sessions = sorted({f.parent.name.split("=", 1)[1] for f in files})
    return pairs, sessions


def build_table(pairs: Iterable[tuple[float, float]], sessions: list[str]) -> dict[str, Any]:
    by_band: dict[int, list[float]] = {}
    total = 0
    for mid, half in pairs:
        by_band.setdefault(band_index(mid), []).append(half)
        total += 1
    if total == 0:
        raise SpreadError("no sane quotes to build a table from")
    bands = []
    for k, low in enumerate(BAND_EDGES):
        values = sorted(by_band.get(k, []))
        high = BAND_EDGES[k + 1] if k + 1 < len(BAND_EDGES) else None
        bands.append(
            {
                "low": low,
                "high": high,
                "n": len(values),
                "median_half_spread": round(statistics.median(values), 6) if values else None,
                "p75_half_spread": round(values[int(0.75 * (len(values) - 1))], 6)
                if values
                else None,
            }
        )
    return {
        "version": VERSION,
        "unit": "index points per unit, half of the bid-ask gap",
        "label": "assumed spread when applied to history (D-073)",
        "min_obs": MIN_OBS,
        "sessions": sessions,
        "n_quotes": total,
        "bands": bands,
    }


def half_spread_points(table: dict[str, Any], price: float) -> tuple[float, int, int]:
    """(half-spread in points, the band the price is in, the band whose number was used)."""
    bands = table["bands"]
    want = band_index(price)
    usable = [k for k, b in enumerate(bands) if b["n"] >= table["min_obs"]]
    if not usable:
        raise SpreadError("no price band has enough observations")
    if want in usable:
        used = want
    else:
        near = min(abs(k - want) for k in usable)
        candidates = [k for k in usable if abs(k - want) == near]
        used = max(candidates, key=lambda k: bands[k]["median_half_spread"])
    return float(bands[used]["median_half_spread"]), want, used


def write_table(table: dict[str, Any], out: str | Path) -> None:
    Path(out).write_text(json.dumps(table, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_table(path: str | Path) -> dict[str, Any]:
    try:
        table = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SpreadError(f"cannot read spread table {path}: {exc}") from exc
    if (
        table.get("version") != VERSION
        or "bands" not in table
        or len(table["bands"]) != len(BAND_EDGES)
    ):
        raise SpreadError("the spread table has an unexpected layout")
    return table


def sessions_covered(table: dict[str, Any]) -> list[date]:
    return [date.fromisoformat(s) for s in table["sessions"]]
