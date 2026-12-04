"""Build the input snapshot for H-020 from hand-downloaded GOLDBEES files and the index store.

NSE data is downloaded by hand (D-042, D-110). This reads those CSV files and never contacts NSE.

* Only files whose date range ends on or before 2025-12-31 are opened. A file for a later year is
  listed as skipped and not read, so the 2026 hold-out is not touched (D-071).
* Closes before each known unit split are divided by its ratio. The one split known is
  2019-12-19, 100 for 1, seen in the files as a close of 3,359.60 followed by 33.55.
* After adjustment, a one-day move above 15% in either series stops the build: an unexplained jump
  is a data problem, not a return.
* Rows are kept for days present in both series only.

Layout of the snapshot::

    series=gold/part.parquet          date, close (split-adjusted)
    series=nifty50-tri/part.parquet   date, tri
    SNAPSHOT.json                     (no timestamps, so equal inputs give an equal hash)
"""

from __future__ import annotations

import csv
import io
import json
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any

import polars as pl
from svetrix_core.common.errors import SvetrixError

from svetrix_lab.vix_premium import LAST_ALLOWED
from svetrix_lab.weekly_snapshot import _outside_git

SPLITS = {date(2019, 12, 19): 100.0}  # first day trading after the split, and the ratio
MAX_DAILY_MOVE = 0.15
_FILE = re.compile(r"^\d{2}-\d{2}-(\d{4})-TO-\d{2}-\d{2}-(\d{4})-GOLDBEES-EQ-N\.csv$")


class MixSnapshotError(SvetrixError):
    """The snapshot cannot be built safely."""


def read_gold(folder: Path, last_date: date = LAST_ALLOWED) -> tuple[dict[date, float], list[str]]:
    """Raw closes by day from the permitted files, and the names of the files not opened."""
    closes: dict[date, float] = {}
    skipped: list[str] = []
    for path in sorted(folder.glob("*.csv")):
        match = _FILE.match(path.name)
        if match is None:
            raise MixSnapshotError(f"unexpected file name {path.name!r}")
        if int(match.group(2)) > last_date.year:
            skipped.append(path.name)
            continue
        reader = csv.reader(io.StringIO(path.read_text(encoding="utf-8-sig")))
        header = [c.strip() for c in next(reader, [])]
        for column in ("Symbol", "Series", "Date", "Close Price"):
            if column not in header:
                raise MixSnapshotError(f"{path.name}: no {column!r} column")
        for line in reader:
            if not line:
                continue
            row = dict(zip(header, line, strict=False))
            try:
                day = datetime.strptime(row["Date"], "%d-%b-%Y").date()
                close = float(row["Close Price"].replace(",", ""))
            except (KeyError, ValueError) as exc:
                raise MixSnapshotError(f"{path.name}: bad row {line[:3]}") from exc
            if row["Symbol"] != "GOLDBEES" or row["Series"] != "EQ":
                raise MixSnapshotError(f"{path.name}: not GOLDBEES EQ on {day}")
            if not close > 0:
                raise MixSnapshotError(f"{path.name}: close is not positive on {day}")
            if day in closes and closes[day] != close:
                raise MixSnapshotError(f"two different closes for {day}")
            if day <= last_date:
                closes[day] = close
    if not closes:
        raise MixSnapshotError(f"no GOLDBEES rows found in {folder}")
    return closes, skipped


def adjust_splits(closes: dict[date, float]) -> dict[date, float]:
    out = {}
    for day, close in closes.items():
        factor = 1.0
        for effective, ratio in SPLITS.items():
            if day < effective:
                factor *= ratio
        out[day] = close / factor
    return out


def check_moves(name: str, series: dict[date, float]) -> None:
    days = sorted(series)
    for before, after in zip(days, days[1:], strict=False):
        move = series[after] / series[before] - 1
        if abs(move) > MAX_DAILY_MOVE:
            raise MixSnapshotError(
                f"{name}: unexplained move of {move:+.1%} from {before} to {after}"
            )


def prepare(
    gold_folder: str | Path,
    index_store_dir: str | Path,
    out_dir: str | Path,
    *,
    last_date: date = LAST_ALLOWED,
) -> dict[str, Any]:
    out = Path(out_dir).expanduser()
    _outside_git(out)
    if out.exists() and any(out.iterdir()):
        raise MixSnapshotError(f"{out} is not empty; choose a new folder")
    raw, skipped = read_gold(Path(gold_folder).expanduser(), last_date)
    gold = adjust_splits(raw)

    series = Path(index_store_dir).expanduser() / "series=nifty50-tri" / "part.parquet"
    if not series.is_file():
        raise MixSnapshotError(f"no Nifty 50 total-return series at {series}")
    frame = pl.read_parquet(series).filter(pl.col("date") <= last_date)
    tri = dict(zip(frame["date"], frame["tri"], strict=True))

    days = sorted(set(gold) & set(tri))
    if len(days) < 400:
        raise MixSnapshotError("too few days are present in both series")
    gold_both = {d: gold[d] for d in days}
    tri_both = {d: tri[d] for d in days}
    check_moves("gold", gold_both)
    check_moves("nifty50-tri", tri_both)

    for name, column, values in (("gold", "close", gold_both), ("nifty50-tri", "tri", tri_both)):
        folder = out / f"series={name}"
        folder.mkdir(parents=True)
        pl.DataFrame({"date": days, column: [values[d] for d in days]}).write_parquet(
            folder / "part.parquet", compression="zstd"
        )
    report = {
        "cut_off": last_date.isoformat(),
        "days": len(days),
        "first": days[0].isoformat(),
        "last": days[-1].isoformat(),
        "splits_applied": {d.isoformat(): r for d, r in SPLITS.items()},
        "files_not_opened": skipped,
        "gold_days_not_in_index": len(set(gold) - set(tri)),
        "index_days_not_in_gold": len(set(tri) - set(gold)),
    }
    (out / "SNAPSHOT.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", "utf-8")
    return report
