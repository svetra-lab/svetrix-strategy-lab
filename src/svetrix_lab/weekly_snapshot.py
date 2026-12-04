"""Build the input snapshot for the weekly iron condor test (H-003).

The experiment reads one folder, so the run manifest can hash everything it used. This builds it
from the private data stores outside the repository, and **leaves out every row after 2025-12-31**:
no candle file, no expiry that ends after that date and no index close. The 2026 hold-out cannot
reach the experiment, even through a mistake in it (D-071).

Layout of the snapshot::

    candles/underlying=NIFTY/expiry=YYYY-MM-DD/trade_date=YYYY-MM-DD.parquet   (copied bytes)
    index_daily/series=nifty50-price/part.parquet                              (filtered rows)
    spread_table.json                                                          (copied bytes)
    SNAPSHOT.json                                                              (no timestamps)

It writes no timestamp anywhere, so building the same inputs twice gives the same hash.
"""

from __future__ import annotations

import json
import shutil
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
from svetrix_core.common.errors import SvetrixError

from svetrix_lab.vix_premium import LAST_ALLOWED


class SnapshotError(SvetrixError):
    """The snapshot cannot be built safely."""


def _outside_git(path: Path) -> None:
    resolved = path.expanduser().resolve()
    for parent in (resolved, *resolved.parents):
        if (parent / ".git").exists():
            raise SnapshotError(f"{resolved} is inside the git repository {parent}")


def _date_from(name: str, prefix: str) -> date:
    try:
        return date.fromisoformat(name.removeprefix(prefix).removesuffix(".parquet"))
    except ValueError as exc:
        raise SnapshotError(f"unexpected name {name!r}") from exc


def prepare(
    recorded_dir: str | Path,
    index_store_dir: str | Path,
    spread_table: str | Path,
    out_dir: str | Path,
    *,
    last_date: date = LAST_ALLOWED,
    expiry_day_only: bool = False,
) -> dict[str, Any]:
    out = Path(out_dir).expanduser()
    _outside_git(out)
    if out.exists() and any(out.iterdir()):
        raise SnapshotError(f"{out} is not empty; choose a new folder")
    source = Path(recorded_dir).expanduser() / "candles" / "underlying=NIFTY"
    if not source.is_dir():
        raise SnapshotError(f"no candles at {source}")

    copied = skipped_late = 0
    expiries: list[str] = []
    for exp_dir in sorted(p for p in source.iterdir() if p.name.startswith("expiry=")):
        expiry = _date_from(exp_dir.name, "expiry=")
        if expiry > last_date:
            skipped_late += sum(1 for _ in exp_dir.glob("trade_date=*.parquet"))
            continue
        files = sorted(exp_dir.glob("trade_date=*.parquet"))
        if not files:
            continue
        dest_dir = out / "candles" / "underlying=NIFTY" / exp_dir.name
        dest_dir.mkdir(parents=True)
        for f in files:
            day = _date_from(f.name, "trade_date=")
            if day > last_date:
                skipped_late += 1
                continue
            if expiry_day_only and day != expiry:
                continue
            shutil.copyfile(f, dest_dir / f.name)
            copied += 1
        expiries.append(expiry.isoformat())

    series = Path(index_store_dir).expanduser() / "series=nifty50-price" / "part.parquet"
    if not series.is_file():
        raise SnapshotError(f"no NIFTY 50 price series at {series}")
    px = pl.read_parquet(series).filter(pl.col("date") <= last_date).sort("date")
    if px.is_empty():
        raise SnapshotError("the index series has no rows up to the cut-off")
    target = out / "index_daily" / "series=nifty50-price"
    target.mkdir(parents=True)
    px.write_parquet(target / "part.parquet", compression="zstd")

    shutil.copyfile(Path(spread_table).expanduser(), out / "spread_table.json")
    report = {
        "cut_off": last_date.isoformat(),
        "candle_files": copied,
        "expiries": len(expiries),
        "first_expiry": expiries[0] if expiries else None,
        "last_expiry": expiries[-1] if expiries else None,
        "candle_files_left_out_after_cut_off": skipped_late,
        "index_rows": px.height,
        "index_last_date": px["date"].max().isoformat(),
    }
    (out / "SNAPSHOT.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", "utf-8")
    return report
