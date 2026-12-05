"""Build the H-021 input snapshot: one adjusted price panel and the point-in-time memberships.

* A company is keyed by the last symbol in its rename chain. On each day the price of the symbol
  it traded under then is used, and another symbol of the chain only where that one has none.
* Splits, consolidations and bonus issues come from NSE's corporate actions list. An action is
  applied only if the raw prices around its ex-date are closer to the action's ratio than to no
  change, so a series the API already adjusted is not adjusted twice. Both cases are listed.
* A one-day move beyond 40% that remains is listed as unexplained. The simulation removes such a
  name from any universe whose lookback contains that day.
* The calendar is the Nifty 50 total-return series. Nothing after 2025-12-31 is written.

Rights issues, demergers and dividends are not adjusted (H-021 names splits and bonus issues).
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
from svetrix_core.common.errors import SvetrixError

from svetrix_lab import stock_data as sd
from svetrix_lab.weekly_snapshot import _outside_git

UNEXPLAINED_UP, UNEXPLAINED_DOWN = 1.4, 0.6
_FACE = re.compile(
    r"(?:split|consolidat).*?from\s+r[se]\.?\s*([\d.]+).*?to\s+r[se]\.?\s*([\d.]+)", re.I
)
_BONUS = re.compile(r"bonus[\s-]*(\d+)\s*:\s*(\d+)", re.I)


class StockSnapshotError(SvetrixError):
    """The snapshot cannot be built safely."""


def action_factor(purpose: str) -> float | None:
    """The number the share count is multiplied by, or None if the text names no such action."""
    factor = 1.0
    found = False
    face = _FACE.search(purpose)
    if face:
        old, new = float(face.group(1).rstrip(".")), float(face.group(2).rstrip("."))
        if old > 0 and new > 0:
            factor *= old / new
            found = True
    bonus = _BONUS.search(purpose)
    if bonus:
        new_shares, held = int(bonus.group(1)), int(bonus.group(2))
        if held > 0:
            factor *= (new_shares + held) / held
            found = True
    return factor if found else None


def read_actions(path: Path) -> tuple[list[tuple[str, date, float, str]], list[str]]:
    """(symbol, ex-date, factor, text) for EQ splits and bonuses, and the lines not understood."""
    actions: dict[tuple[str, date], tuple[float, str]] = {}
    unread: list[str] = []
    for row in csv.DictReader(io.StringIO(path.read_text(encoding="utf-8-sig"))):
        purpose = row["PURPOSE"].strip()
        lower = purpose.lower()
        if row["SERIES"].strip() != "EQ" or not any(
            k in lower for k in ("split", "bonus", "consolidat")
        ):
            continue
        factor = action_factor(purpose)
        if factor is None:
            unread.append(f"{row['SYMBOL'].strip()} {row['EX-DATE']}: {purpose}")
            continue
        key = (row["SYMBOL"].strip(), sd._parse_day(row["EX-DATE"]))
        previous = actions.get(key)
        if previous is None or previous[1] != purpose:
            combined = factor * (previous[0] if previous else 1.0)
            actions[key] = (combined, purpose)
    return [(s, d, f, text) for (s, d), (f, text) in sorted(actions.items())], unread


def adjust(
    raw: dict[date, float], actions: list[tuple[date, float]]
) -> tuple[dict[date, float], list[tuple[date, float]], list[tuple[date, float]]]:
    """Adjusted closes, the actions applied and the actions the prices did not show."""
    days = sorted(raw)
    applied, ignored = [], []
    for ex_date, factor in sorted(actions):
        before = [d for d in days if d < ex_date]
        after = [d for d in days if d >= ex_date]
        if not before or not after:
            continue
        ratio = raw[before[-1]] / raw[after[0]]
        if abs(math.log(ratio / factor)) < abs(math.log(ratio)):
            applied.append((ex_date, factor))
        else:
            ignored.append((ex_date, factor))
    out = {}
    for day in days:
        divisor = math.prod(f for ex_date, f in applied if day < ex_date)
        out[day] = raw[day] / divisor
    return out, applied, ignored


def unexplained(adjusted: dict[date, float]) -> list[tuple[date, float]]:
    days = sorted(adjusted)
    out = []
    for before, after in zip(days, days[1:], strict=False):
        ratio = adjusted[after] / adjusted[before]
        if ratio > UNEXPLAINED_UP or ratio < UNEXPLAINED_DOWN:
            out.append((after, round(ratio - 1, 4)))
    return out


def join_chain(
    parts: list[tuple[str, date, date]], prices: dict[str, dict[date, tuple[float, float]]]
) -> dict[date, tuple[float, float]]:
    out: dict[date, tuple[float, float]] = {}
    for symbol, first, last in parts:
        for day, value in prices.get(symbol, {}).items():
            if first <= day <= last:
                out[day] = value
    for symbol, _, _ in reversed(parts):
        for day, value in prices.get(symbol, {}).items():
            out.setdefault(day, value)
    return out


def prepare(
    raw_dir: str | Path,
    price_dir: str | Path,
    index_store_dir: str | Path,
    actions_file: str | Path,
    out_dir: str | Path,
) -> dict[str, Any]:
    raw_path, prices_path = Path(raw_dir).expanduser(), Path(price_dir).expanduser()
    out = Path(out_dir).expanduser()
    _outside_git(out)
    if out.exists() and any(out.iterdir()):
        raise StockSnapshotError(f"{out} is not empty; choose a new folder")
    memberships = sd.read_memberships(raw_path)
    renames = sd.read_renames(raw_path / "symbolchange.csv")
    missing = [
        s for s in sd.all_symbols(memberships, renames) if not sd._file(prices_path, s).is_file()
    ]
    if missing:
        raise StockSnapshotError(
            f"{len(missing)} symbol(s) have not been fetched, first {missing[0]}"
        )
    series = Path(index_store_dir).expanduser() / "series=nifty50-tri" / "part.parquet"
    tri = pl.read_parquet(series).filter(
        (pl.col("date") >= sd.FIRST_DAY) & (pl.col("date") <= sd.LAST_DAY)
    )
    calendar = set(tri["date"].to_list())

    companies: dict[str, list[tuple[str, date, date]]] = {}
    members: dict[str, list[str]] = {}
    for day, symbols in sorted(memberships.items()):
        keys = set()
        for symbol in symbols:
            parts = sd.chain(symbol, day, renames)
            key = parts[-1][0]
            companies.setdefault(key, parts)
            keys.add(key)
        members[day.isoformat()] = sorted(keys)

    actions, unread = read_actions(Path(actions_file).expanduser())
    by_symbol: dict[str, list[tuple[date, float]]] = {}
    for symbol, ex_date, factor, _ in actions:
        if sd.FIRST_DAY <= ex_date <= sd.LAST_DAY:
            by_symbol.setdefault(symbol, []).append((ex_date, factor))

    rows: dict[str, list[Any]] = {"company": [], "date": [], "adj": [], "close": [], "value": []}
    flags: dict[str, Any] = {
        "unexplained": {},
        "applied": [],
        "not_seen_in_prices": [],
        "empty": [],
    }
    for key, parts in sorted(companies.items()):
        prices = {s: sd.read_prices(prices_path, s) for s, _, _ in parts}
        joined = {d: v for d, v in join_chain(parts, prices).items() if d in calendar}
        if not joined:
            flags["empty"].append(key)
            continue
        company_actions = sorted({a for s, _, _ in parts for a in by_symbol.get(s, [])})
        closes = {d: v[0] for d, v in joined.items()}
        adjusted, applied, ignored = adjust(closes, company_actions)
        flags["applied"] += [f"{key} {d} x{f:g}" for d, f in applied]
        flags["not_seen_in_prices"] += [f"{key} {d} x{f:g}" for d, f in ignored]
        jumps = unexplained(adjusted)
        if jumps:
            flags["unexplained"][key] = [[d.isoformat(), move] for d, move in jumps]
        for day in sorted(joined):
            close, volume = joined[day]
            rows["company"].append(key)
            rows["date"].append(day)
            rows["adj"].append(adjusted[day])
            rows["close"].append(close)
            rows["value"].append(close * volume)

    out.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_parquet(out / "panel.parquet", compression="zstd")
    tri.select("date", "tri").sort("date").write_parquet(out / "nifty50-tri.parquet")
    (out / "members.json").write_text(json.dumps(members, sort_keys=True), "utf-8")
    flags["unread_actions"] = unread
    (out / "flags.json").write_text(json.dumps(flags, indent=1, sort_keys=True), "utf-8")
    report = {
        "cut_off": sd.LAST_DAY.isoformat(),
        "rebalance_dates": sorted(members),
        "companies": len(companies),
        "companies_without_prices": len(flags["empty"]),
        "actions_applied": len(flags["applied"]),
        "actions_not_seen_in_prices": len(flags["not_seen_in_prices"]),
        "companies_with_unexplained_moves": len(flags["unexplained"]),
        "action_lines_not_understood": len(unread),
    }
    (out / "SNAPSHOT.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", "utf-8")
    return report
