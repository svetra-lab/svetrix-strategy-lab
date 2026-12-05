"""Data for H-021: hand-downloaded NSE files plus daily closes from the Groww API.

NSE files are downloaded by hand (D-110) and only read here. Prices come from the Groww API, read
only, for 2020-01-01 to 2025-12-31. No later date is ever requested (H-021, D-071).

* Membership: series EQ company shares (ISIN starting ``INE``) in each rebalance date's bhavcopy.
* A company that changed its symbol is followed through NSE's symbol-change list, so every symbol
  it traded under is fetched and the series are joined by date.
* The fetch writes one file per symbol and skips files that exist, so it can be stopped and
  resumed. A symbol the API returns nothing for gets an empty file and is counted.
"""

from __future__ import annotations

import csv
import io
import re
import time
import zipfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
from svetrix_core.common.errors import SvetrixError

FIRST_DAY = date(2020, 1, 1)
LAST_DAY = date(2025, 12, 31)
REQUEST_DAYS = 150


class StockDataError(SvetrixError):
    """An input file is not what it should be."""


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig")


def _parse_day(text: str) -> date:
    text = text.strip()
    for pattern in ("%Y-%m-%d", "%d-%b-%Y"):
        try:
            return datetime.strptime(text, pattern).date()
        except ValueError:
            continue
    raise StockDataError(f"unreadable date {text!r}")


def read_bhavcopy(path: Path) -> tuple[date, list[str]]:
    """The trade date and the EQ company symbols of one equity bhavcopy, old or new format."""
    with zipfile.ZipFile(path) as archive:
        text = archive.read(archive.namelist()[0]).decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows:
        raise StockDataError(f"{path.name}: empty")
    old = "SYMBOL" in rows[0]
    names = (
        ("SYMBOL", "SERIES", "ISIN", "TIMESTAMP")
        if old
        else (
            "TckrSymb",
            "SctySrs",
            "ISIN",
            "TradDt",
        )
    )
    if any(n not in rows[0] for n in names):
        raise StockDataError(f"{path.name}: unexpected columns")
    symbol, series, isin, stamp = names
    days = {_parse_day(r[stamp]) for r in rows}
    if len(days) != 1:
        raise StockDataError(f"{path.name}: more than one trade date")
    symbols = sorted(
        {r[symbol].strip() for r in rows if r[series].strip() == "EQ" and r[isin].startswith("INE")}
    )
    return days.pop(), symbols


def read_memberships(folder: Path) -> dict[date, list[str]]:
    out: dict[date, list[str]] = {}
    for path in sorted(folder.glob("*.zip")):
        day, symbols = read_bhavcopy(path)
        if day in out:
            raise StockDataError(f"two bhavcopy files for {day}")
        out[day] = symbols
    if not out:
        raise StockDataError(f"no bhavcopy files in {folder}")
    return out


@dataclass(frozen=True)
class Rename:
    old: str
    new: str
    effective: date


def read_renames(path: Path) -> list[Rename]:
    out = []
    for row in csv.reader(io.StringIO(_read_text(path))):
        if len(row) < 4 or row[1].strip() == "OLD SYMBOL":
            continue
        out.append(Rename(row[1].strip(), row[2].strip(), _parse_day(row[3])))
    return out


def chain(symbol: str, as_of: date, renames: Iterable[Rename]) -> list[tuple[str, date, date]]:
    """The symbols one company used, each with the first and last day it applies.

    ``symbol`` is the name in force on ``as_of``. Changes before ``as_of`` are followed backwards
    and changes after it forwards. Changes before the price history starts are ignored.
    """
    changes = sorted((r for r in renames if r.effective >= FIRST_DAY), key=lambda r: r.effective)
    back: list[Rename] = []
    name, before = symbol, as_of
    while True:
        found = [r for r in changes if r.new == name and r.effective <= before]
        if not found:
            break
        back.insert(0, found[-1])
        name, before = found[-1].old, found[-1].effective - timedelta(days=1)
    forward: list[Rename] = []
    name, after = symbol, as_of
    while True:
        found = [r for r in changes if r.old == name and r.effective > after]
        if not found:
            break
        forward.append(found[0])
        name, after = found[0].new, found[0].effective
    steps = back + forward
    if not steps:
        return [(symbol, FIRST_DAY, LAST_DAY)]
    out, start = [], FIRST_DAY
    for step in steps:
        out.append((step.old, start, step.effective - timedelta(days=1)))
        start = step.effective
    out.append((steps[-1].new, start, LAST_DAY))
    return out


def all_symbols(memberships: dict[date, list[str]], renames: list[Rename]) -> list[str]:
    names: set[str] = set()
    for day, symbols in memberships.items():
        for symbol in symbols:
            names.update(part for part, _, _ in chain(symbol, day, renames))
    return sorted(names)


def _file(folder: Path, symbol: str) -> Path:
    return folder / f"{re.sub(r'[^A-Za-z0-9&-]', '_', symbol)}.parquet"


Get = Callable[[str, dict[str, Any]], Any]


def fetch_symbol(get: Get, symbol: str) -> dict[date, float]:
    out: dict[date, float] = {}
    cursor = FIRST_DAY
    while cursor <= LAST_DAY:
        end = min(cursor + timedelta(days=REQUEST_DAYS - 1), LAST_DAY)
        payload = get(
            "/historical/candles",
            {
                "exchange": "NSE",
                "segment": "CASH",
                "groww_symbol": f"NSE-{symbol}",
                "start_time": f"{cursor.isoformat()} 00:00:00",
                "end_time": f"{end.isoformat()} 23:59:59",
                "candle_interval": "1day",
            },
        )
        for row in payload.get("candles") or []:
            day = date.fromisoformat(str(row[0])[:10])
            if row[4] is not None and row[4] > 0 and FIRST_DAY <= day <= LAST_DAY:
                volume = row[5] if len(row) > 5 and isinstance(row[5], (int, float)) else 0
                out[day] = (float(row[4]), float(volume))
        cursor = end + timedelta(days=1)
    return out


def fetch_all(
    get: Get,
    symbols: list[str],
    folder: Path,
    *,
    sleep: Callable[[float], None] = time.sleep,
    report: Callable[[str], None] = print,
) -> dict[str, int]:
    folder.mkdir(parents=True, exist_ok=True)
    counts = {"fetched": 0, "skipped": 0, "empty": 0, "failed": 0}
    for number, symbol in enumerate(symbols, 1):
        target = _file(folder, symbol)
        if target.exists():
            counts["skipped"] += 1
            continue
        for attempt in range(3):
            try:
                rows = fetch_symbol(get, symbol)
                break
            except Exception as exc:  # noqa: BLE001 - any API failure is retried, then recorded
                if attempt == 2:
                    report(f"FAILED {symbol}: {type(exc).__name__}: {str(exc)[:100]}")
                    rows = None
                else:
                    sleep(30 * (attempt + 1))
        if rows is None:
            counts["failed"] += 1
            continue
        days = sorted(rows)
        frame = pl.DataFrame(
            {
                "date": days,
                "close": [rows[d][0] for d in days],
                "volume": [rows[d][1] for d in days],
            },
            schema={"date": pl.Date, "close": pl.Float64, "volume": pl.Float64},
        )
        frame.write_parquet(target.with_suffix(".tmp"), compression="zstd")
        target.with_suffix(".tmp").rename(target)
        counts["fetched"] += 1
        counts["empty"] += int(not days)
        if number % 100 == 0:
            report(f"{number}/{len(symbols)} {counts}")
    return counts


def read_prices(folder: Path, symbol: str) -> dict[date, tuple[float, float]]:
    path = _file(folder, symbol)
    if not path.is_file():
        return {}
    frame = pl.read_parquet(path)
    return {
        d: (c, v)
        for d, c, v in zip(frame["date"], frame["close"], frame["volume"], strict=True)
        if d <= LAST_DAY
    }
