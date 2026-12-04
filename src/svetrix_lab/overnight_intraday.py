"""H-002: a short iron butterfly held overnight or intraday on NIFTY weekly options.

Everything here follows ``hypotheses/H-002.yaml``, which was merged before this code was written:

* Universe: every regular Thursday NIFTY weekly expiry from 2021-01-01 to 2025-08-28 (as H-007).
  The eligible entry sessions of an expiry are its recorded sessions before the expiry day, so at
  most four. Tuesday expiries from 2025-09-02 are reported separately and never gated.
* Windows (ADR-010): develop to 2025-06-30 is the gate. The snapshot holds no row after
  2025-12-31, so the 2026 hold-out cannot reach this code (D-071).
* Structure: the forward is the strike where call close and put close are nearest equal at the
  decision bar, plus call minus put. The at-the-money strike is the listed strike nearest the
  forward (the lower on a tie). Sell that call and put, buy the call and put 100 points beyond.
* Arm O (overnight): decide at the close of the 15:20 IST bar, fill at the next bar's open
  (15:21), exit at the open of the 09:21 bar of the next recorded session.
* Arm D (intraday): decide at the close of the 09:20 bar, fill at 09:21, exit at the open of the
  15:21 bar of the same session.
* Fills, costs, lot size: the assumed half-spread on entry and exit, the core cost model per order
  on the date of that order, 65 units. A trade is skipped and counted if any of its eight fills
  has no usable candle.

Nothing that depends on the data raises once a run has started, because a raise still counts as a
trial (H-012). Bad parameters, an unreadable snapshot and a missing cost rate are caught by
``preflight`` before anything is counted.
"""

from __future__ import annotations

import json
import statistics
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
from svetrix_core.common.errors import SvetrixError

from svetrix_lab import expiry_day as ed
from svetrix_lab import spreads
from svetrix_lab import weekly_condor as wc
from svetrix_lab.evaluation.controls import paired_block_bootstrap
from svetrix_lab.evaluation.costs import recorded_spread
from svetrix_lab.evaluation.evaluate import evaluate
from svetrix_lab.evaluation.records import parse_records
from svetrix_lab.evaluation.sweep import net_pnl
from svetrix_lab.vix_premium import LAST_ALLOWED

# (hour, minute) in UTC. 09:15 IST is 03:45 UTC and 15:30 IST is 10:00 UTC.
EVENING_DECISION, EVENING_FILL = (9, 50), (9, 51)  # 15:20 and 15:21 IST
MORNING_DECISION, MORNING_FILL = (3, 50), (3, 51)  # 09:20 and 09:21 IST
MAX_ENTRY_SESSIONS = 4
MIN_SAMPLE = 600
BLOCK = 20
ARMS = ("O", "D")
_PARAMS = {"arm", "n_boot"}


class OvernightError(SvetrixError):
    """The H-002 inputs or parameters are invalid."""


@dataclass(frozen=True)
class RoundTrip:
    record: dict[str, Any]
    entry: date
    exit: date
    gross_paise: int
    verified: bool
    unverified: tuple[str, ...]
    fallback_fills: int


def _bar_at(
    frame: pl.DataFrame, at: tuple[int, int], column: str
) -> dict[tuple[float, str], float]:
    rows = frame.filter((pl.col("ts").dt.hour() == at[0]) & (pl.col("ts").dt.minute() == at[1]))
    return {
        (k, t): v
        for k, t, v in zip(rows["strike"], rows["option_type"], rows[column], strict=True)
        if v is not None
    }


def price_round_trip(
    sel: wc.Selection,
    exit_open: dict[tuple[float, str], float],
    entry: date,
    exit_day: date,
    table: dict[str, Any],
    cost_fn: wc.CostFn,
) -> tuple[RoundTrip | None, str | None]:
    """The butterfly entered at ``sel`` and closed at ``exit_open``, in integer paise."""
    exits = []
    for _, kind, strike, _ in sel.legs:
        price = exit_open.get((strike, kind))
        if price is None:
            return None, "missing_exit_leg"
        if not price > 0:
            return None, "bad_exit_price"
        exits.append(price)
    fills: list[dict[str, Any]] = []
    gross = 0
    verified, unverified, fallback = True, set(), 0
    for (label, _, _, entry_price), exit_price in zip(sel.legs, exits, strict=True):
        entry_side = "sell" if label.startswith("short") else "buy"
        exit_side = "buy" if entry_side == "sell" else "sell"
        entry_paise, exit_paise = wc._paise(entry_price), wc._paise(exit_price)
        sign = 1 if entry_side == "sell" else -1
        gross += sign * (entry_paise - exit_paise) * wc.UNITS
        for side, price, paise, day in (
            (entry_side, entry_price, entry_paise, entry),
            (exit_side, exit_price, exit_paise, exit_day),
        ):
            half, want, used = spreads.half_spread_points(table, price)
            fallback += 1 if want != used else 0
            fee = cost_fn(day, side, paise * wc.UNITS)
            verified &= fee.verified
            unverified.update(fee.unverified)
            fills.append(
                {
                    "side": side,
                    "value_paise": paise * wc.UNITS,
                    "half_spread_paise": int(round(half * 100 * wc.UNITS)),
                    "fee_paise": fee.total,
                }
            )
    record = {
        "day": entry.isoformat(),
        "gross_pnl_paise": gross,
        "fills": fills,
        "strategy": True,
        "rule": False,
    }
    trip = RoundTrip(record, entry, exit_day, gross, verified, tuple(sorted(unverified)), fallback)
    return trip, None


def _sessions(folder: Path) -> list[date]:
    return sorted(
        date.fromisoformat(f.stem.removeprefix("trade_date="))
        for f in folder.glob("trade_date=*.parquet")
    )


def build_trades(
    snapshot: Path, arm: str, cost_fn: wc.CostFn
) -> tuple[dict[str, list[RoundTrip]], Counter[str]]:
    table = spreads.read_table(snapshot / "spread_table.json")
    trades: dict[str, list[RoundTrip]] = {"develop": [], "validate": [], "tuesday": []}
    skips: Counter[str] = Counter()
    base = snapshot / "candles" / "underlying=NIFTY"
    taken: set[date] = set()  # entry days already traded on a nearer expiry
    for expiry in ed._expiries(snapshot):
        group, why = ed.group_of(expiry)
        if group is None:
            if why:
                skips[why] += 1
            continue
        folder = base / f"expiry={expiry}"
        days = _sessions(folder)
        if expiry not in days:
            skips[f"{group}.no_expiry_day_file"] += 1
            continue
        entries = [d for d in days if d < expiry][:MAX_ENTRY_SESSIONS]
        for day in entries:
            if day in taken:
                # Around a holiday two expiries' windows list the same session. It is traded once,
                # on the nearest expiry (expiries are visited in date order).
                skips[f"{group}.day_taken_by_nearer_expiry"] += 1
                continue
            taken.add(day)
            if arm == "O":
                later = [d for d in days if d > day]
                if not later:
                    skips[f"{group}.no_next_session"] += 1
                    continue
                exit_day = later[0]
                decision, fill, leave = EVENING_DECISION, EVENING_FILL, MORNING_FILL
            else:
                exit_day = day
                decision, fill, leave = MORNING_DECISION, MORNING_FILL, EVENING_FILL
            try:
                entry_frame = pl.read_parquet(folder / f"trade_date={day}.parquet")
                exit_frame = (
                    entry_frame
                    if exit_day == day
                    else pl.read_parquet(folder / f"trade_date={exit_day}.parquet")
                )
            except (OSError, pl.exceptions.PolarsError):
                skips[f"{group}.unreadable_file"] += 1
                continue
            sel, why = ed.select_structure(
                _bar_at(entry_frame, decision, "close"), _bar_at(entry_frame, fill, "open"), "S"
            )
            if sel is None:
                skips[f"{group}.{why}"] += 1
                continue
            trip, why = price_round_trip(
                sel, _bar_at(exit_frame, leave, "open"), day, exit_day, table, cost_fn
            )
            if trip is None:
                skips[f"{group}.{why}"] += 1
                continue
            trades[group].append(trip)
    return trades, skips


def is_long_night(trip: RoundTrip) -> bool:
    """A night that spans a weekend or a holiday: three or more calendar days to the exit."""
    return (trip.exit - trip.entry).days >= 3


def verdict(harness_passed: bool, ci_low: float | None, positive_years: int) -> dict[str, bool]:
    return ed.verdict(harness_passed, ci_low, positive_years)


def _check_params(params: dict[str, Any]) -> dict[str, Any]:
    unknown = set(params) - _PARAMS
    if unknown:
        raise OvernightError(f"overnight_intraday_butterfly: unknown params {sorted(unknown)}")
    p = {"n_boot": 2000, **params}
    if p.get("arm") not in ARMS:
        raise OvernightError(f"params.arm must be one of {ARMS}")
    if isinstance(p["n_boot"], bool) or not isinstance(p["n_boot"], int) or p["n_boot"] < 1:
        raise OvernightError("params.n_boot must be a positive integer")
    return p


def _cost_problems(snapshot: Path, cost_fn: wc.CostFn) -> list[str]:
    """A buy and a sell on every session date the run can trade, so a missing rate shows first."""
    base = snapshot / "candles" / "underlying=NIFTY"
    failed: list[tuple[date, str]] = []
    seen: set[date] = set()
    for expiry in ed._expiries(snapshot):
        group, _ = ed.group_of(expiry)
        if group is None:
            continue
        for day in _sessions(base / f"expiry={expiry}"):
            if day in seen:
                continue
            seen.add(day)
            for side in ("buy", "sell"):
                try:
                    cost_fn(day, side, 100_000)
                except SvetrixError as exc:
                    failed.append((day, str(exc)))
                    break
    if not failed:
        return []
    first, why = min(failed)
    return [f"no cost rate for {len(failed)} session date(s), first {first.isoformat()}: {why}"]


def _record_problems(snapshot: Path, arm: str, cost_fn: wc.CostFn) -> list[str]:
    """Build the arm's trade records and run the harness's own record check. No result is computed.

    The first H-002 runs failed on a duplicate day that only the real data had (D-100), so the
    records are built here and parsed exactly as the harness will parse them.
    """
    from svetrix_lab.evaluation.records import EvaluationError

    trades, _ = build_trades(snapshot, arm, cost_fn)
    problems = []
    for group, trips in trades.items():
        try:
            parse_records([t.record for t in trips])
        except (EvaluationError, SvetrixError) as exc:
            problems.append(f"{group} records are not valid for the harness: {exc}")
    return problems


def preflight(params: dict[str, Any], seed: int, snapshot: Path) -> list[str]:
    """Problems that would make a run fail, found without computing any result. Empty is good."""
    problems: list[str] = []
    try:
        _check_params(params)
    except OvernightError as exc:
        problems.append(str(exc))
    for rel in (
        "spread_table.json",
        "SNAPSHOT.json",
        "index_daily/series=nifty50-price/part.parquet",
    ):
        if not (snapshot / rel).is_file():
            problems.append(f"snapshot is missing {rel}")
    if not any((snapshot / "candles" / "underlying=NIFTY").glob("expiry=*")):
        problems.append("snapshot has no candles")
    if not problems:
        try:
            spreads.read_table(snapshot / "spread_table.json")
            cut = json.loads((snapshot / "SNAPSHOT.json").read_text(encoding="utf-8"))["cut_off"]
            if date.fromisoformat(cut) > LAST_ALLOWED:
                problems.append(f"snapshot cut-off {cut} is after {LAST_ALLOWED}: hold-out data")
            cost = wc.default_cost_fn()
            problems.extend(_cost_problems(snapshot, cost))
            if not problems and "arm" in params:
                problems.extend(_record_problems(snapshot, params["arm"], cost))
        except (spreads.SpreadError, wc.WeeklyCondorError, KeyError, ValueError, OSError) as exc:
            problems.append(str(exc))
    return problems


def _nets(trips: list[RoundTrip], percent: int) -> list[float]:
    records = [t.record for t in trips]
    return [net_pnl(r, recorded_spread(percent)) for r in parse_records(records)] if records else []


def _mean(values: list[float]) -> float | str:
    return "undefined" if not values else wc._rupees(statistics.fmean(values))


def run(params: dict[str, Any], seed: int, snapshot: Path, cost_fn: wc.CostFn | None = None):
    from svetrix_lab.experiments import ExperimentResult

    p = _check_params(params)
    cost = cost_fn or wc.default_cost_fn()
    arm = p["arm"]
    trades, skips = build_trades(snapshot, arm, cost)
    dev, val, tue = trades["develop"], trades["validate"], trades["tuesday"]
    everything = dev + val + tue

    metrics: dict[str, Any] = {
        "arm": arm,
        "units": wc.UNITS,
        "spread_is_assumed": True,
        "costs_verified": all(t.verified for t in everything),
        "costs_unverified_sources": "; ".join(sorted({u for t in everything for u in t.unverified}))
        or "none",
        "fills_with_borrowed_spread_band": sum(t.fallback_fills for t in everything),
        "develop.n": len(dev),
        "validate_thursday.n": len(val),
        "tuesday_regime.n": len(tue),
        "develop.enough_sample": len(dev) >= MIN_SAMPLE,
    }
    for reason, count in sorted(skips.items()):
        metrics[f"skipped.{reason}"] = count

    harness_passed, ci_low = False, None
    if len(dev) >= max(MIN_SAMPLE, 2 * BLOCK):
        report = evaluate(
            {
                "experiment": f"H-002 arm {arm}",
                "seed": seed,
                "records": [t.record for t in dev],
                "alpha": 0.05,
                "n_boot": p["n_boot"],
                "block": BLOCK,
                "stress_percent": 120,
            }
        )
        harness_passed = report["passed"]
        ci = report["controls"]["intervals"]["stay_flat"]
        ci_low = ci["low"]
        metrics["develop.harness_failures"] = "; ".join(report["failures"]) or "none"
        metrics["develop.ci_low_rupees"] = wc._rupees(ci_low)
        metrics["develop.ci_high_rupees"] = wc._rupees(ci["high"])
        m = report["metrics"]
        metrics["develop.hit_rate"] = round(m["hit_rate"], 4)
        metrics["develop.worst_trade_rupees"] = wc._rupees(min(t.gross_paise for t in dev))
        metrics["develop.max_drawdown_rupees"] = wc._rupees(m["max_drawdown_paise"])
    else:
        metrics["develop.harness_failures"] = "too few trades to judge"

    for name, group in (("develop", dev), ("validate_thursday", val), ("tuesday_regime", tue)):
        for percent, tag in ((100, "assumed"), (150, "x1.5"), (200, "x2")):
            metrics[f"{name}.mean_rupees_at_{tag}_spread"] = _mean(_nets(group, percent))
        nets = _nets(group, 100)
        metrics[f"{name}.median_rupees_at_assumed_spread"] = (
            "undefined" if not nets else wc._rupees(statistics.median(nets))
        )
        metrics[f"{name}.gross_mean_rupees"] = _mean([t.gross_paise for t in group])

    by_year: dict[int, list[float]] = {}
    for t in everything:
        by_year.setdefault(t.entry.year, []).extend(_nets([t], 100))
    for year in sorted(by_year):
        metrics[f"year.{year}.n"] = len(by_year[year])
        metrics[f"year.{year}.mean_rupees"] = wc._rupees(statistics.fmean(by_year[year]))
    positive_years = sum(
        1 for y in ed.GATE_YEARS if y in by_year and statistics.fmean(by_year[y]) > 0
    )
    metrics["develop.positive_gate_years"] = positive_years

    long_nights = [t for t in dev if is_long_night(t)]
    short_nights = [t for t in dev if not is_long_night(t)]
    metrics["develop.long_night.n"] = len(long_nights)
    metrics["develop.long_night.mean_rupees"] = _mean(_nets(long_nights, 100))
    metrics["develop.short_night.n"] = len(short_nights)
    metrics["develop.short_night.mean_rupees"] = _mean(_nets(short_nights, 100))

    # The replication of the asymmetry: gross overnight minus gross intraday on the same entry
    # days. Descriptive. It reads both arms' trades and adds no trial.
    other_arm = "D" if arm == "O" else "O"
    other, _ = build_trades(snapshot, other_arm, cost)
    mine = {t.entry: t.gross_paise for t in dev}
    theirs = {t.entry: t.gross_paise for t in other["develop"]}
    common = sorted(set(mine) & set(theirs))
    metrics["develop.paired_days"] = len(common)
    if len(common) >= 2 * BLOCK:
        o_series = [(mine if arm == "O" else theirs)[d] for d in common]
        d_series = [(theirs if arm == "O" else mine)[d] for d in common]
        interval = paired_block_bootstrap(
            o_series,
            d_series,
            "overnight_minus_intraday_gross",
            block=BLOCK,
            n_boot=p["n_boot"],
            seed=seed,
        )
        metrics["develop.gross_overnight_minus_intraday_mean_rupees"] = wc._rupees(
            interval.mean_difference
        )
        metrics["develop.gross_overnight_minus_intraday_ci_low_rupees"] = wc._rupees(interval.low)
        metrics["develop.gross_overnight_minus_intraday_ci_high_rupees"] = wc._rupees(interval.high)
    else:
        metrics["develop.gross_overnight_minus_intraday_mean_rupees"] = "undefined"

    metrics.update(verdict(harness_passed, ci_low, positive_years))
    return ExperimentResult(metrics=metrics, trade_count=len(everything))
