"""H-003: a weekly NIFTY iron condor held to expiry, net of an assumed spread and every charge.

Everything here follows ``hypotheses/H-003.yaml``, which was merged before this code was written:

* Universe: every weekly NIFTY expiry in the option backfill. A trade belongs to a window only if
  its entry session and its expiry both fall inside it (the purge). The snapshot holds no row after
  2025-12-31, so the 2026 hold-out cannot reach this code (D-071).
* Entry: the first recorded session before the expiry. The decision is taken from the close of the
  09:20 IST bar, and the fills happen at the next bar's open (09:21), never the same bar. The
  one-bar delay stress fills at 09:22 instead and is reported, not used to decide.
* Strikes: the forward is the strike where call close and put close are nearest equal, plus call
  minus put. The straddle S is that strike's call plus put. The short put is the highest listed
  strike at or below forward minus 1.25 S, the short call the lowest listed strike at or above
  forward plus 1.25 S, and each long wing is 50 or 100 points beyond.
* Fills: a bought leg pays the fill bar's open plus the assumed half-spread, a sold leg receives it
  minus the half-spread. Never a high or a low. The spread is an assumed spread (D-073).
* Exit: none. Held to expiry and settled in cash against the NIFTY 50 close of the expiry date.
* Costs: the core cost model per entry order, plus an exercise charge on an in-the-money long leg.
  One lot is normalised to 65 units.

Nothing that depends on the data raises once a run has started, because a raise still counts as a
trial (H-012). Missing legs become counted skips and a thin sample becomes a failed verdict. Bad
parameters and an unreadable snapshot are caught by ``preflight`` before anything is counted.
"""

from __future__ import annotations

import json
import statistics
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

import polars as pl
from svetrix_core.common.errors import SvetrixError

from svetrix_lab import spreads
from svetrix_lab.evaluation.costs import recorded_spread
from svetrix_lab.evaluation.evaluate import evaluate
from svetrix_lab.evaluation.records import parse_records
from svetrix_lab.evaluation.sweep import net_pnl
from svetrix_lab.vix_premium import DEVELOP, LAST_ALLOWED, VALIDATE

UNITS = 65
ENTRY_MULTIPLE = 1.25
DECISION_MINUTE = 50  # 09:20 IST is 03:50 UTC
FILL_MINUTE = 51  # the next bar
WINGS = (50, 100)
MIN_SAMPLE = 70
EXERCISE_STT_PERCENT = Decimal("0.125")  # assumed and unverified, see _exercise_fee
BLOCK = 4
_PARAMS = {"wing", "n_boot", "delay_stress"}


class WeeklyCondorError(SvetrixError):
    """The H-003 inputs or parameters are invalid."""


@dataclass(frozen=True)
class Fee:
    """Cost of one order from a cost model, with whether every rate behind it is verified."""

    total: int  # paise
    verified: bool
    unverified: tuple[str, ...] = ()


CostFn = Callable[[date, str, int], Fee]


def default_cost_fn() -> CostFn:
    """The core cost model's order cost. Needs a svetrix-core release that includes it."""
    try:
        from svetrix_core.costs.model import order_cost
        from svetrix_core.costs.rates import load_rates
    except ImportError as exc:
        raise WeeklyCondorError(
            "the cost model is not in the installed svetrix-core; pin a release that has it"
        ) from exc
    table = load_rates()

    def fee(on: date, side: str, turnover_paise: int) -> Fee:
        b = order_cost(table, on, side, turnover_paise)
        return Fee(b.total, b.verified, tuple(b.unverified_sources))

    return fee


def _paise(price: float) -> int:
    return int(Decimal(str(price)).scaleb(2).quantize(Decimal(1), rounding=ROUND_HALF_UP))


def _exercise_fee(intrinsic_value_paise: int) -> int:
    """STT on an in-the-money long leg at expiry, charged to the buyer on the intrinsic value.

    The core rate table does not model it. 0.125% is the project's own note of the rate before
    2026-04-01 (costs, margin and regulation) and is unverified. It is small: a 100-point wing is at
    most about Rs 8 a trade.
    """
    return int(
        (Decimal(intrinsic_value_paise) * EXERCISE_STT_PERCENT / 100).quantize(
            Decimal(1), rounding=ROUND_HALF_UP
        )
    )


@dataclass(frozen=True)
class Selection:
    forward: float
    straddle: float
    legs: tuple[tuple[str, str, float, float], ...]  # (label, kind, strike, fill open)


def select_condor(
    decision_close: dict[tuple[float, str], float],
    fill_open: dict[tuple[float, str], float],
    wing: int,
) -> tuple[Selection | None, str | None]:
    """Choose the four strikes, or return the reason the week is skipped."""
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
    reach = ENTRY_MULTIPLE * straddle
    puts = [k for (k, kind) in fill_open if kind == "PE" and k <= forward - reach]
    calls = [k for (k, kind) in fill_open if kind == "CE" and k >= forward + reach]
    if not puts or not calls:
        return None, "no_short_strike"
    short_put, short_call = max(puts), min(calls)
    wanted = [
        ("short_put", "PE", short_put),
        ("long_put", "PE", short_put - wing),
        ("short_call", "CE", short_call),
        ("long_call", "CE", short_call + wing),
    ]
    legs = []
    for label, kind, strike in wanted:
        price = fill_open.get((strike, kind))
        if price is None:
            return None, "missing_leg"
        if not price > 0:
            return None, "bad_price"
        legs.append((label, kind, strike, price))
    return Selection(forward, straddle, tuple(legs)), None


@dataclass(frozen=True)
class Trade:
    record: dict[str, Any]
    put_gross: int
    call_gross: int
    verified: bool
    unverified: tuple[str, ...]
    fallback_fills: int


def price_trade(
    sel: Selection,
    entry: date,
    expiry: date,
    settle: float,
    table: dict[str, Any],
    cost_fn: CostFn,
) -> Trade:
    """One condor as a harness record, with everything in integer paise."""
    fills, gross = [], {"PE": 0, "CE": 0}
    verified, unverified, fallback = True, set(), 0
    for label, kind, strike, price in sel.legs:
        side = "sell" if label.startswith("short") else "buy"
        entry_paise = _paise(price)
        intrinsic = max(strike - settle, 0.0) if kind == "PE" else max(settle - strike, 0.0)
        exit_paise = _paise(intrinsic)
        sign = 1 if side == "sell" else -1
        gross[kind] += sign * (entry_paise - exit_paise) * UNITS
        value = entry_paise * UNITS
        half, want, used = spreads.half_spread_points(table, price)
        fallback += 1 if want != used else 0
        fee = cost_fn(entry, side, value)
        verified &= fee.verified
        unverified.update(fee.unverified)
        total_fee = fee.total
        if side == "buy" and exit_paise > 0:  # exercise charge on an in-the-money long leg
            total_fee += _exercise_fee(exit_paise * UNITS)
        fills.append(
            {
                "side": side,
                "value_paise": value,
                "half_spread_paise": int(round(half * 100 * UNITS)),
                "fee_paise": total_fee,
            }
        )
    record = {
        "day": entry.isoformat(),
        "gross_pnl_paise": gross["PE"] + gross["CE"],
        "fills": fills,
        "strategy": True,
        "rule": False,
    }
    return Trade(record, gross["PE"], gross["CE"], verified, tuple(sorted(unverified)), fallback)


def _expiries(snapshot: Path) -> dict[date, list[date]]:
    base = snapshot / "candles" / "underlying=NIFTY"
    out: dict[date, list[date]] = {}
    for exp in sorted(p for p in base.glob("expiry=*") if p.is_dir()):
        days = sorted(
            date.fromisoformat(f.stem.removeprefix("trade_date="))
            for f in exp.glob("trade_date=*.parquet")
        )
        if days:
            out[date.fromisoformat(exp.name.removeprefix("expiry="))] = days
    return out


def _bar(frame: pl.DataFrame, minute: int, column: str) -> dict[tuple[float, str], float]:
    rows = frame.filter((pl.col("ts").dt.hour() == 3) & (pl.col("ts").dt.minute() == minute))
    return {
        (k, t): v
        for k, t, v in zip(rows["strike"], rows["option_type"], rows[column], strict=True)
        if v is not None
    }


def window_of(entry: date, expiry: date) -> str | None:
    """'develop', 'validate', 'purged' (straddles an end) or None (outside both)."""
    for name, (lo, hi) in (("develop", DEVELOP), ("validate", VALIDATE)):
        if lo <= entry and expiry <= hi:
            return name
    if entry <= DEVELOP[1] < expiry or entry <= VALIDATE[1] < expiry:
        return "purged"
    return None


def build_trades(
    snapshot: Path, wing: int, cost_fn: CostFn, delay: int = 0
) -> tuple[dict[str, list[Trade]], Counter[str]]:
    table = spreads.read_table(snapshot / "spread_table.json")
    px = pl.read_parquet(snapshot / "index_daily" / "series=nifty50-price" / "part.parquet")
    close = dict(zip(px["date"], px["close"], strict=True))
    trades: dict[str, list[Trade]] = {"develop": [], "validate": []}
    skips: Counter[str] = Counter()
    for expiry, days in _expiries(snapshot).items():
        entry = days[0]
        window = window_of(entry, expiry)
        if window is None:
            continue
        if window == "purged":
            skips["purged"] += 1
            continue
        if expiry not in close:
            skips[f"{window}.no_expiry_close"] += 1
            continue
        file = snapshot / "candles" / "underlying=NIFTY" / f"expiry={expiry}"
        frame = pl.read_parquet(file / f"trade_date={entry}.parquet")
        sel, why = select_condor(
            _bar(frame, DECISION_MINUTE, "close"), _bar(frame, FILL_MINUTE + delay, "open"), wing
        )
        if sel is None:
            skips[f"{window}.{why}"] += 1
            continue
        trades[window].append(price_trade(sel, entry, expiry, close[expiry], table, cost_fn))
    return trades, skips


def verdict(
    harness_passed: bool, stay_flat_ci_low: float | None, validate_mean: float | None
) -> dict[str, bool]:
    """The registered conditions for one arm, each alone and then all together."""
    out = {
        "develop.harness_passed": bool(harness_passed),
        "develop.ci_low_above_zero": stay_flat_ci_low is not None and stay_flat_ci_low > 0,
        "validate.mean_above_zero": validate_mean is not None and validate_mean > 0,
    }
    out["passes_all_failure_conditions"] = all(out.values())
    return out


def _check_params(params: dict[str, Any]) -> dict[str, Any]:
    unknown = set(params) - _PARAMS
    if unknown:
        raise WeeklyCondorError(f"weekly_iron_condor: unknown params {sorted(unknown)}")
    p = {"n_boot": 2000, "delay_stress": True, **params}
    if p.get("wing") not in WINGS:
        raise WeeklyCondorError(f"params.wing must be one of {WINGS}")
    if isinstance(p["n_boot"], bool) or not isinstance(p["n_boot"], int) or p["n_boot"] < 1:
        raise WeeklyCondorError("params.n_boot must be a positive integer")
    if not isinstance(p["delay_stress"], bool):
        raise WeeklyCondorError("params.delay_stress must be true or false")
    return p


def preflight(params: dict[str, Any], seed: int, snapshot: Path) -> list[str]:
    """Problems that would make a run fail, found without computing any result. Empty is good."""
    problems: list[str] = []
    try:
        _check_params(params)
    except WeeklyCondorError as exc:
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
            default_cost_fn()
        except (spreads.SpreadError, WeeklyCondorError, KeyError, ValueError, OSError) as exc:
            problems.append(str(exc))
    return problems


def _rupees(paise: float | int | None) -> float | str:
    return "undefined" if paise is None else round(paise / 100, 2)


def _window_stats(records: list[dict[str, Any]], percent: int) -> tuple[float, float] | None:
    if not records:
        return None
    parsed = parse_records(records)
    rows = [net_pnl(r, recorded_spread(percent)) for r in parsed]
    return statistics.fmean(rows), float(statistics.median(rows))


def run(params: dict[str, Any], seed: int, snapshot: Path, cost_fn: CostFn | None = None):
    from svetrix_lab.experiments import ExperimentResult

    p = _check_params(params)
    cost = cost_fn or default_cost_fn()
    wing = p["wing"]
    trades, skips = build_trades(snapshot, wing, cost)
    dev, val = trades["develop"], trades["validate"]
    dev_rec, val_rec = [t.record for t in dev], [t.record for t in val]

    metrics: dict[str, Any] = {
        "wing": wing,
        "units": UNITS,
        "spread_is_assumed": True,
        "costs_verified": all(t.verified for t in dev + val),
        "costs_unverified_sources": "; ".join(sorted({u for t in dev + val for u in t.unverified}))
        or "none",
        "exercise_charge_verified": False,
        "fills_with_borrowed_spread_band": sum(t.fallback_fills for t in dev + val),
        "develop.n": len(dev),
        "validate.n": len(val),
        "develop.enough_sample": len(dev) >= MIN_SAMPLE,
    }
    for reason, count in sorted(skips.items()):
        metrics[f"skipped.{reason}"] = count

    harness_passed, ci_low = False, None
    if len(dev) >= max(MIN_SAMPLE, 2 * BLOCK):
        report = evaluate(
            {
                "experiment": f"H-003 wing {wing}",
                "seed": seed,
                "records": dev_rec,
                "alpha": 0.05,
                "n_boot": p["n_boot"],
                "block": BLOCK,
                "stress_percent": 120,
            }
        )
        harness_passed = report["passed"]
        ci_low = report["controls"]["intervals"]["stay_flat"]["low"]
        metrics["develop.harness_failures"] = "; ".join(report["failures"]) or "none"
        metrics["develop.ci_low_rupees"] = _rupees(ci_low)
        metrics["develop.ci_high_rupees"] = _rupees(
            report["controls"]["intervals"]["stay_flat"]["high"]
        )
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

    for name, rows in (("develop", dev_rec), ("validate", val_rec)):
        for percent in (100, 150, 200):
            stats = _window_stats(rows, percent)
            tag = {100: "assumed", 150: "x1.5", 200: "x2"}[percent]
            metrics[f"{name}.mean_rupees_at_{tag}_spread"] = (
                "undefined" if stats is None else _rupees(stats[0])
            )
    val_stats = _window_stats(val_rec, 100)
    metrics["validate.median_rupees_at_assumed_spread"] = (
        "undefined" if val_stats is None else _rupees(val_stats[1])
    )

    for side, getter in (("put", lambda t: t.put_gross), ("call", lambda t: t.call_gross)):
        if dev:
            net = [
                getter(t)
                - sum(
                    f["half_spread_paise"] + f["fee_paise"]
                    for f in t.record["fills"][(0 if side == "put" else 2) :][:2]
                )
                for t in dev
            ]
            metrics[f"develop.{side}_side_mean_rupees"] = _rupees(statistics.fmean(net))

    if p["delay_stress"] and len(dev) > 0:
        delayed, _ = build_trades(snapshot, wing, cost, delay=1)
        stats = _window_stats([t.record for t in delayed["develop"]], 100)
        metrics["develop.mean_rupees_one_bar_later"] = (
            "undefined" if stats is None else _rupees(stats[0])
        )
        metrics["develop.n_one_bar_later"] = len(delayed["develop"])

    half = Counter()
    sums: dict[str, float] = {}
    for t in dev + val:
        year, month = t.record["day"][:4], int(t.record["day"][5:7])
        key = f"{year}H{1 if month <= 6 else 2}"
        half[key] += 1
        sums[key] = sums.get(key, 0.0) + net_pnl(parse_records([t.record])[0], recorded_spread(100))
    for key in sorted(half):
        metrics[f"half.{key}.n"] = half[key]
        metrics[f"half.{key}.mean_rupees"] = _rupees(sums[key] / half[key])

    validate_mean = None if val_stats is None else val_stats[0]
    metrics.update(verdict(harness_passed, ci_low, validate_mean))
    return ExperimentResult(metrics=metrics, trade_count=len(dev) + len(val))
