"""H-007: expiry-day defined-risk structures on Thursday NIFTY expiries, net of spread and charges.

Everything here follows ``hypotheses/H-007.yaml``, which was merged before this code was written:

* Universe: every NIFTY weekly expiry from 2021-01-01 to 2025-08-28 that falls on a Thursday. An
  expiry moved earlier by a holiday is not a Thursday and is counted as skipped. The Tuesday
  expiries from 2025-09-02 are reported separately and never pooled or gated.
* Windows (ADR-010): develop to 2025-06-30 is the gate. The Thursday expiries of Jul to Aug 2025
  are reported, not judged, because there are too few. The snapshot holds no row after 2025-12-31,
  so the 2026 hold-out cannot reach this code (D-071).
* Entry: the expiry day itself. The decision is taken from the close of the 09:20 IST bar and the
  fills happen at the next bar's open (09:21), never the same bar.
* Strikes: the forward is the strike where call close and put close are nearest equal, plus call
  minus put. The at-the-money strike is the listed strike nearest the forward (the lower one on a
  tie). Arm S sells that call and put and buys the call and put 100 points beyond. Arm L buys them.
* Fills, costs, lot size: as H-003 (the same ``price_trade``). A bought leg pays the fill bar's
  open plus the assumed half-spread, a sold leg receives it minus the half-spread.
* Exit: none. Held to expiry and settled in cash against the NIFTY 50 close of the expiry date.

Nothing that depends on the data raises once a run has started, because a raise still counts as a
trial (H-012). Missing legs become counted skips and a thin sample becomes a failed verdict. Bad
parameters and an unreadable snapshot are caught by ``preflight`` before anything is counted.
"""

from __future__ import annotations

import json
import statistics
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
from svetrix_core.common.errors import SvetrixError

from svetrix_lab import spreads
from svetrix_lab import weekly_condor as wc
from svetrix_lab.evaluation.costs import recorded_spread
from svetrix_lab.evaluation.evaluate import evaluate
from svetrix_lab.evaluation.records import parse_records
from svetrix_lab.evaluation.sweep import net_pnl
from svetrix_lab.vix_premium import DEVELOP, LAST_ALLOWED

WING = 100
DECISION_MINUTE = 50  # 09:20 IST is 03:50 UTC
FILL_MINUTE = 51  # the next bar
MIN_SAMPLE = 200
BLOCK = 4
ARMS = ("S", "L")
THURSDAY_FIRST = date(2021, 1, 1)
THURSDAY_LAST = date(2025, 8, 28)
TUESDAY_FIRST = date(2025, 9, 1)
GATE_YEARS = (2021, 2022, 2023, 2024)
MIN_POSITIVE_YEARS = 3
_PARAMS = {"arm", "n_boot", "delay_stress"}


class ExpiryDayError(SvetrixError):
    """The H-007 inputs or parameters are invalid."""


def select_structure(
    decision_close: dict[tuple[float, str], float],
    fill_open: dict[tuple[float, str], float],
    arm: str,
) -> tuple[wc.Selection | None, str | None]:
    """Choose the legs, or return the reason the expiry is skipped."""
    pairs = [
        (abs(decision_close[(k, "CE")] - decision_close[(k, "PE")]), k)
        for (k, kind) in decision_close
        if kind == "CE" and (k, "PE") in decision_close
    ]
    if not pairs:
        return None, "no_decision_pair"
    _, k0 = min(pairs)
    call, put = decision_close[(k0, "CE")], decision_close[(k0, "PE")]
    straddle = call + put
    if not straddle > 0:
        return None, "bad_straddle"
    forward = k0 + call - put
    listed = sorted(k for (k, kind) in fill_open if kind == "CE" and (k, "PE") in fill_open)
    if not listed:
        return None, "no_listed_strike"
    atm = min(listed, key=lambda k: (abs(k - forward), k))
    if arm == "S":
        wanted = [
            ("short_call", "CE", atm),
            ("short_put", "PE", atm),
            ("long_call", "CE", atm + WING),
            ("long_put", "PE", atm - WING),
        ]
    else:
        wanted = [("long_call", "CE", atm), ("long_put", "PE", atm)]
    legs = []
    for label, kind, strike in wanted:
        price = fill_open.get((strike, kind))
        if price is None:
            return None, "missing_leg"
        if not price > 0:
            return None, "bad_price"
        legs.append((label, kind, strike, price))
    return wc.Selection(forward, straddle, tuple(legs)), None


def group_of(expiry: date) -> tuple[str | None, str | None]:
    """(group, skip reason). Groups are develop, validate (Thursday) and tuesday (reported)."""
    if THURSDAY_FIRST <= expiry <= THURSDAY_LAST:
        if expiry.weekday() != 3:
            return None, "not_thursday"
        return ("develop" if expiry <= DEVELOP[1] else "validate"), None
    if TUESDAY_FIRST <= expiry <= LAST_ALLOWED:
        if expiry.weekday() != 1:
            return None, "tuesday_regime.not_tuesday"
        return "tuesday", None
    return None, None


def _expiries(snapshot: Path) -> list[date]:
    base = snapshot / "candles" / "underlying=NIFTY"
    return sorted(
        date.fromisoformat(p.name.removeprefix("expiry="))
        for p in base.glob("expiry=*")
        if p.is_dir()
    )


def build_trades(
    snapshot: Path, arm: str, cost_fn: wc.CostFn, delay: int = 0
) -> tuple[dict[str, list[wc.Trade]], Counter[str]]:
    table = spreads.read_table(snapshot / "spread_table.json")
    px = pl.read_parquet(snapshot / "index_daily" / "series=nifty50-price" / "part.parquet")
    close = dict(zip(px["date"], px["close"], strict=True))
    trades: dict[str, list[wc.Trade]] = {"develop": [], "validate": [], "tuesday": []}
    skips: Counter[str] = Counter()
    for expiry in _expiries(snapshot):
        group, why = group_of(expiry)
        if group is None:
            if why:
                skips[why] += 1
            continue
        if expiry not in close:
            skips[f"{group}.no_expiry_close"] += 1
            continue
        file = (
            snapshot
            / "candles"
            / "underlying=NIFTY"
            / f"expiry={expiry}"
            / f"trade_date={expiry}.parquet"
        )
        if not file.is_file():
            skips[f"{group}.no_entry_file"] += 1
            continue
        frame = pl.read_parquet(file)
        sel, why = select_structure(
            wc._bar(frame, DECISION_MINUTE, "close"),
            wc._bar(frame, FILL_MINUTE + delay, "open"),
            arm,
        )
        if sel is None:
            skips[f"{group}.{why}"] += 1
            continue
        trades[group].append(wc.price_trade(sel, expiry, expiry, close[expiry], table, cost_fn))
    return trades, skips


def verdict(harness_passed: bool, ci_low: float | None, positive_years: int) -> dict[str, bool]:
    """The registered failure conditions for one arm, each alone and then all together."""
    out = {
        "develop.harness_passed": bool(harness_passed),
        "develop.ci_low_above_zero": ci_low is not None and ci_low > 0,
        "develop.positive_in_enough_years": positive_years >= MIN_POSITIVE_YEARS,
    }
    out["passes_all_failure_conditions"] = all(out.values())
    return out


def _check_params(params: dict[str, Any]) -> dict[str, Any]:
    unknown = set(params) - _PARAMS
    if unknown:
        raise ExpiryDayError(f"expiry_day_structures: unknown params {sorted(unknown)}")
    p = {"n_boot": 2000, "delay_stress": True, **params}
    if p.get("arm") not in ARMS:
        raise ExpiryDayError(f"params.arm must be one of {ARMS}")
    if isinstance(p["n_boot"], bool) or not isinstance(p["n_boot"], int) or p["n_boot"] < 1:
        raise ExpiryDayError("params.n_boot must be a positive integer")
    if not isinstance(p["delay_stress"], bool):
        raise ExpiryDayError("params.delay_stress must be true or false")
    return p


def preflight(params: dict[str, Any], seed: int, snapshot: Path) -> list[str]:
    """Problems that would make a run fail, found without computing any result. Empty is good."""
    problems: list[str] = []
    try:
        _check_params(params)
    except ExpiryDayError as exc:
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
        except (spreads.SpreadError, wc.WeeklyCondorError, KeyError, ValueError, OSError) as exc:
            problems.append(str(exc))
    return problems


def _cost_problems(snapshot: Path, cost_fn: wc.CostFn) -> list[str]:
    """Look up the cost of a buy and a sell on every expiry date the run will trade.

    A missing dated rate raises inside a run, and a raise counts as a trial (D-097). Doing the
    lookups here finds it first. The turnover is a placeholder; only the rate dates matter.
    """
    failed: list[tuple[date, str]] = []
    for expiry in _expiries(snapshot):
        group, _ = group_of(expiry)
        if group is None:
            continue
        for side in ("buy", "sell"):
            try:
                cost_fn(expiry, side, 100_000)
            except SvetrixError as exc:
                failed.append((expiry, str(exc)))
                break
    if not failed:
        return []
    first, why = failed[0]
    return [f"no cost rate for {len(failed)} expiry date(s), first {first.isoformat()}: {why}"]


def _rupees(paise: float | int | None) -> float | str:
    return wc._rupees(paise)


def _nets(records: list[dict[str, Any]], percent: int) -> list[float]:
    return [net_pnl(r, recorded_spread(percent)) for r in parse_records(records)] if records else []


def run(params: dict[str, Any], seed: int, snapshot: Path, cost_fn: wc.CostFn | None = None):
    from svetrix_lab.experiments import ExperimentResult

    p = _check_params(params)
    cost = cost_fn or wc.default_cost_fn()
    arm = p["arm"]
    trades, skips = build_trades(snapshot, arm, cost)
    dev, val, tue = trades["develop"], trades["validate"], trades["tuesday"]
    dev_rec = [t.record for t in dev]
    everything = dev + val + tue

    metrics: dict[str, Any] = {
        "arm": arm,
        "units": wc.UNITS,
        "spread_is_assumed": True,
        "costs_verified": all(t.verified for t in everything),
        "costs_unverified_sources": "; ".join(sorted({u for t in everything for u in t.unverified}))
        or "none",
        "exercise_charge_verified": False,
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
                "experiment": f"H-007 arm {arm}",
                "seed": seed,
                "records": dev_rec,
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
        metrics["develop.ci_low_rupees"] = _rupees(ci_low)
        metrics["develop.ci_high_rupees"] = _rupees(ci["high"])
        for row in report["sweep"]:
            metrics[f"develop.{row['name']}.mean_rupees"] = _rupees(row["mean_paise"])
            metrics[f"develop.{row['name']}.median_rupees"] = _rupees(row["median_paise"])
        m = report["metrics"]
        metrics["develop.hit_rate"] = round(m["hit_rate"], 4)
        metrics["develop.worst_trade_rupees"] = _rupees(
            min(t.record["gross_pnl_paise"] for t in dev)
        )
        metrics["develop.max_drawdown_rupees"] = _rupees(m["max_drawdown_paise"])
    else:
        metrics["develop.harness_failures"] = "too few trades to judge"

    for name, group in (("develop", dev), ("validate_thursday", val), ("tuesday_regime", tue)):
        for percent, tag in ((100, "assumed"), (150, "x1.5"), (200, "x2")):
            nets = _nets([t.record for t in group], percent)
            metrics[f"{name}.mean_rupees_at_{tag}_spread"] = (
                "undefined" if not nets else _rupees(statistics.fmean(nets))
            )
        nets = _nets([t.record for t in group], 100)
        metrics[f"{name}.median_rupees_at_assumed_spread"] = (
            "undefined" if not nets else _rupees(statistics.median(nets))
        )

    by_year: dict[int, list[float]] = {}
    for t in everything:
        by_year.setdefault(int(t.record["day"][:4]), []).extend(_nets([t.record], 100))
    positive_years = 0
    for year in sorted(by_year):
        mean = statistics.fmean(by_year[year])
        metrics[f"year.{year}.n"] = len(by_year[year])
        metrics[f"year.{year}.mean_rupees"] = _rupees(mean)
    for year in GATE_YEARS:
        if year in by_year and statistics.fmean(by_year[year]) > 0:
            positive_years += 1
    metrics["develop.positive_gate_years"] = positive_years

    if p["delay_stress"] and dev:
        delayed, _ = build_trades(snapshot, arm, cost, delay=1)
        nets = _nets([t.record for t in delayed["develop"]], 100)
        metrics["develop.mean_rupees_one_bar_later"] = (
            "undefined" if not nets else _rupees(statistics.fmean(nets))
        )
        metrics["develop.n_one_bar_later"] = len(delayed["develop"])

    metrics.update(verdict(harness_passed, ci_low, positive_years))
    return ExperimentResult(metrics=metrics, trade_count=len(everything))
