"""H-012: does the gap between India VIX squared and the next 5-day realised variance of NIFTY
depend on a regime score? Descriptive. It is not a trading result.

Everything below is fixed by the hypothesis file ``hypotheses/H-012.yaml`` and the data-handling
rules in the documentation vault, written before any real run:

* Hold-out (2026) is refused. Rows after 2025-12-31 are dropped at load, so they cannot enter.
* A decision day is a NIFTY trading day with a clean India VIX close. Days with a quarantined or
  missing VIX row (2021-02-12, 2021-03-30, the Saturday session 2024-03-02) are skipped. Nothing
  is forward-filled.
* The forward window is the next 5 NIFTY trading days after the decision close. A decision belongs
  to a window only if its whole forward window ends inside that window (a purge), so develop never
  sees validation data and validation never sees hold-out data.
* Terciles are cut on the develop decisions and applied unchanged to validation.
* Units: India VIX is in percentage points, so VIX squared is in percent squared. Realised variance
  is the sum of squared daily log returns, scaled by 252 over the number of days, times 10,000.
"""

from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
from svetrix_core.common.errors import SvetrixError

DEVELOP = (date(2021, 1, 1), date(2025, 6, 30))
VALIDATE = (date(2025, 7, 1), date(2025, 12, 31))
LAST_ALLOWED = VALIDATE[1]  # nothing after this date is ever read (hold-out, D-071)
SCORES = ("vix_percentile_252", "vix_minus_rv10")
YEAR = 252
FORWARD = 5
BACK = 10
RANGE = 252
_PARAMS = {"score", "block", "n_boot", "tail_trim"}
UNDEFINED = "undefined"


class VixPremiumError(SvetrixError):
    """The H-012 experiment inputs are invalid."""


@dataclass(frozen=True)
class Decision:
    day: date
    premium: float  # VIX squared minus forward realised variance, percent squared
    forward_rv: float
    score: float
    lag_score: float | None  # the score one trading day earlier, for the lag check


def read_inputs(snapshot: Path) -> tuple[list[date], list[float], dict[date, float]]:
    """NIFTY dates and closes and the clean VIX closes, all up to LAST_ALLOWED only."""
    try:
        px = pl.read_parquet(snapshot / "series=nifty50-price" / "part.parquet")
        vx = pl.read_parquet(snapshot / "series=india-vix" / "part.parquet")
    except (OSError, pl.exceptions.PolarsError) as exc:
        raise VixPremiumError(f"cannot read the index store at {snapshot}: {exc}") from exc
    px = px.filter(pl.col("date") <= LAST_ALLOWED).sort("date")
    vx = vx.filter(pl.col("date") <= LAST_ALLOWED).sort("date")
    if px.height < 400 or vx.height < 400:
        raise VixPremiumError("the store holds too few rows for this experiment")
    return (
        px["date"].to_list(),
        px["close"].to_list(),
        dict(zip(vx["date"], vx["close"], strict=True)),
    )


def _sum_sq(returns: list[float]) -> float:
    return sum(r * r for r in returns)


def build_decisions(
    dates: list[date], closes: list[float], vix: dict[date, float], score: str
) -> tuple[list[Decision], list[date]]:
    """Every valid decision, oldest first, with its forward window end date for the purge."""
    if score not in SCORES:
        raise VixPremiumError(f"score must be one of {SCORES}")
    ret = [math.nan] + [math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes))]
    vix_days = sorted(vix)
    pos = {d: k for k, d in enumerate(vix_days)}
    vix_vals = [vix[d] for d in vix_days]

    def score_at(i: int) -> float | None:
        d = dates[i]
        if d not in pos:
            return None
        if score == "vix_percentile_252":
            k = pos[d]
            if k + 1 < RANGE:
                return None
            window = vix_vals[k + 1 - RANGE : k + 1]
            return sum(1 for v in window if v <= vix[d]) / RANGE
        if i - BACK + 1 < 1:
            return None
        rv10 = 100.0 * math.sqrt(YEAR / BACK * _sum_sq(ret[i - BACK + 1 : i + 1]))
        return vix[d] - rv10

    out: list[Decision] = []
    ends: list[date] = []
    for i in range(1, len(dates) - FORWARD):
        s = score_at(i)
        if s is None:
            continue
        rv_fwd = YEAR / FORWARD * _sum_sq(ret[i + 1 : i + 1 + FORWARD]) * 10_000.0
        lag = score_at(i - 1) if i >= 1 else None
        out.append(Decision(dates[i], vix[dates[i]] ** 2 - rv_fwd, rv_fwd, s, lag))
        ends.append(dates[i + FORWARD])
    return out, ends


def in_window(
    decisions: list[Decision], ends: list[date], window: tuple[date, date]
) -> list[Decision]:
    """Decisions that start inside the window and whose forward window also ends inside it."""
    lo, hi = window
    return [d for d, e in zip(decisions, ends, strict=True) if lo <= d.day and e <= hi]


def tercile_cuts(scores: list[float]) -> tuple[float, float]:
    low, high = statistics.quantiles(scores, n=3, method="inclusive")
    return low, high


def label(score: float, cuts: tuple[float, float]) -> int:
    """0 bottom, 1 middle, 2 top. Scores equal to a cut fall in the lower group."""
    return 0 if score <= cuts[0] else (1 if score <= cuts[1] else 2)


def group_means(decisions: list[Decision], labels: list[int]) -> list[float | None]:
    sums, counts = [0.0] * 3, [0] * 3
    for d, k in zip(decisions, labels, strict=True):
        sums[k] += d.premium
        counts[k] += 1
    return [sums[k] / counts[k] if counts[k] else None for k in range(3)]


def _diff(means: list[float | None]) -> float | None:
    return None if means[0] is None or means[2] is None else means[2] - means[0]


def block_bootstrap_diff(
    premiums: list[float], labels: list[int], *, block: int, n_boot: int, seed: int
) -> tuple[float, float]:
    """95% interval for mean(top) minus mean(bottom). Circular blocks of consecutive decision days
    keep the 5-day overlap and the persistence of the series."""
    n = len(premiums)
    if n < 2 * block:
        raise VixPremiumError("too few decisions for the bootstrap")
    rng = random.Random(seed)
    diffs: list[float] = []
    for _ in range(n_boot):
        s = [0.0, 0.0, 0.0]
        c = [0, 0, 0]
        taken = 0
        while taken < n:
            start = rng.randrange(n)
            for j in range(min(block, n - taken)):
                idx = (start + j) % n
                s[labels[idx]] += premiums[idx]
                c[labels[idx]] += 1
            taken += min(block, n - taken)
        if c[0] and c[2]:
            diffs.append(s[2] / c[2] - s[0] / c[0])
    diffs.sort()
    if len(diffs) < n_boot // 2:
        raise VixPremiumError("the bootstrap produced too few usable resamples")
    return diffs[int(0.025 * (len(diffs) - 1))], diffs[int(0.975 * (len(diffs) - 1))]


def _empty_group_result(
    decisions: list[Decision], labels: list[int], means: list[float | None]
) -> dict[str, Any]:
    def r(x: float | None) -> float | None:
        return None if x is None else round(x, 6)

    return {
        "n": len(decisions),
        "group_n_bottom": labels.count(0),
        "group_n_middle": labels.count(1),
        "group_n_top": labels.count(2),
        "mean_bottom": r(means[0]),
        "mean_middle": r(means[1]),
        "mean_top": r(means[2]),
        "top_minus_bottom": None,
        "ci_low": None,
        "ci_high": None,
        "monotonic": False,
        "tail_trimmed_top_minus_bottom": None,
        "lag1_top_minus_bottom": None,
        "passes": False,
    }


def evaluate_window(
    decisions: list[Decision], cuts: tuple[float, float], p: dict[str, Any], seed: int
) -> dict[str, Any]:
    labels = [label(d.score, cuts) for d in decisions]
    means = group_means(decisions, labels)
    diff = _diff(means)
    if means[0] is None or means[2] is None:
        # Under the develop cut-offs this window has no day in the top or bottom tercile, so top
        # minus bottom does not exist. The registered conditions cannot be met, and the window
        # fails with the undefined statistics left empty. Nothing is invented or filled in.
        return _empty_group_result(decisions, labels, means)
    low, high = block_bootstrap_diff(
        [d.premium for d in decisions], labels, block=p["block"], n_boot=p["n_boot"], seed=seed
    )
    # Tail-only check: drop the largest forward-variance days and recompute with the same labels.
    cutoff = sorted(d.forward_rv for d in decisions)[int((1 - p["tail_trim"]) * len(decisions)) - 1]
    kept = [(d, k) for d, k in zip(decisions, labels, strict=True) if d.forward_rv <= cutoff]
    tail = _diff(group_means([d for d, _ in kept], [k for _, k in kept]))
    # Lag check: assign terciles from the score one trading day earlier.
    lagged = [(d, label(d.lag_score, cuts)) for d in decisions if d.lag_score is not None]
    lag = _diff(group_means([d for d, _ in lagged], [k for _, k in lagged]))
    monotonic = all(m is not None for m in means) and means[0] < means[1] < means[2]  # type: ignore[operator]
    passes = bool(
        monotonic and low > 0 and tail is not None and tail > 0 and lag is not None and lag > 0
    )

    def r(x: float | None) -> float | None:
        return None if x is None else round(x, 6)

    return {
        "n": len(decisions),
        "group_n_bottom": labels.count(0),
        "group_n_middle": labels.count(1),
        "group_n_top": labels.count(2),
        "mean_bottom": r(means[0]),
        "mean_middle": r(means[1]),
        "mean_top": r(means[2]),
        "top_minus_bottom": r(diff),
        "ci_low": r(low),
        "ci_high": r(high),
        "monotonic": monotonic,
        "tail_trimmed_top_minus_bottom": r(tail),
        "lag1_top_minus_bottom": r(lag),
        "passes": passes,
    }


def run(params: dict[str, Any], seed: int, snapshot: Path):
    """Experiment entry point. Imported lazily by the experiment table to avoid a cycle."""
    from svetrix_lab.experiments import ExperimentResult

    unknown = set(params) - _PARAMS
    if unknown:
        raise VixPremiumError(f"vix_variance_premium: unknown params {sorted(unknown)}")
    p = {"block": 5, "n_boot": 2000, "tail_trim": 0.05, **params}
    if p.get("score") not in SCORES:
        raise VixPremiumError(f"params.score must be one of {SCORES}")
    for key in ("block", "n_boot"):
        if isinstance(p[key], bool) or not isinstance(p[key], int) or p[key] < 1:
            raise VixPremiumError(f"params.{key} must be a positive integer")
    if not isinstance(p["tail_trim"], int | float) or not 0 < p["tail_trim"] < 0.5:
        raise VixPremiumError("params.tail_trim must be between 0 and 0.5")

    dates, closes, vix = read_inputs(snapshot)
    decisions, ends = build_decisions(dates, closes, vix, p["score"])
    dev = in_window(decisions, ends, DEVELOP)
    val = in_window(decisions, ends, VALIDATE)
    if len(dev) < 1000:
        raise VixPremiumError(f"only {len(dev)} develop decisions; the hypothesis needs 1000")
    cuts = tercile_cuts([d.score for d in dev])
    results = {
        "develop": evaluate_window(dev, cuts, p, seed),
        "validate": evaluate_window(val, cuts, p, seed),
    }
    metrics: dict[str, Any] = {
        "score": p["score"],
        "cut_low": round(cuts[0], 6),
        "cut_high": round(cuts[1], 6),
    }
    for window, res in results.items():
        # The run manifest accepts only int, float, str and bool. A statistic that does not exist
        # (an empty tercile) is recorded as the text "undefined", never as null or a made-up number.
        metrics.update({f"{window}.{k}": UNDEFINED if v is None else v for k, v in res.items()})
    metrics["passes_all_failure_conditions"] = all(r["passes"] for r in results.values())
    return ExperimentResult(metrics=metrics, trade_count=len(dev) + len(val))
