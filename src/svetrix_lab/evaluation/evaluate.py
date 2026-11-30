"""Run the sweep, the controls and the checks on one input file and give a pass or fail.

The pass rule is fixed here and printed in the report, so it is written before any result:
1. at the recorded spread and at the stressed spread, mean and median net result are above zero;
2. when the strategy chose among candidate days, the random-entry p-value is at most ``alpha``;
3. when a baseline rule is marked, the strategy beats it with an interval that excludes zero;
4. no veto check fails and every reported metric matches its recomputation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from svetrix_lab.evaluation.checks import (
    check_costs_applied,
    check_filter_effective,
    compare_reported,
    recompute_metrics,
)
from svetrix_lab.evaluation.controls import paired_block_bootstrap, random_entry_control
from svetrix_lab.evaluation.costs import default_scenarios, recorded_spread
from svetrix_lab.evaluation.records import EvaluationError, parse_records
from svetrix_lab.evaluation.sweep import net_pnl, run_sweep

PASS_RULE = (
    "recorded spread and stressed spread: mean and median net > 0; "
    "random-entry p <= alpha when days were chosen; "
    "beats the marked baseline rule with an interval above zero when one is marked; "
    "no veto failure and reported metrics match recomputation"
)
_REQUIRED = {"experiment", "seed", "records"}
_OPTIONAL = {
    "alpha",
    "n_draws",
    "n_boot",
    "block",
    "flat_bps",
    "stress_percent",
    "has_filter",
    "reported",
}


def _positive_int(spec: dict[str, Any], key: str, default: int) -> int:
    value = spec.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise EvaluationError(f"{key} must be a positive integer")
    return value


def evaluate(spec: dict[str, Any]) -> dict[str, Any]:
    """Return the full report. ``report['passed']`` is the verdict and ``failures`` the reasons."""
    if not isinstance(spec, dict):
        raise EvaluationError("the evaluation input must be a mapping")
    missing, extra = _REQUIRED - set(spec), set(spec) - _REQUIRED - _OPTIONAL
    if missing or extra:
        raise EvaluationError(
            f"evaluation input: missing {sorted(missing)}, unknown {sorted(extra)}"
        )
    seed = spec["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise EvaluationError("seed must be an integer")
    alpha = spec.get("alpha", 0.05)
    if isinstance(alpha, bool) or not isinstance(alpha, int | float) or not 0 < alpha < 1:
        raise EvaluationError("alpha must be between 0 and 1")
    n_draws = _positive_int(spec, "n_draws", 2000)
    n_boot = _positive_int(spec, "n_boot", 2000)
    block = _positive_int(spec, "block", 5)
    stress = _positive_int(spec, "stress_percent", 120)
    flat = tuple(spec.get("flat_bps", (0, 10, 20, 50)))

    records = parse_records(spec["records"])
    scenarios = default_scenarios(flat, stress)
    sweep = run_sweep(records, scenarios)
    by_name = {s.name: s for s in sweep}
    observed_name, stress_name = "recorded_spread", f"recorded_spread_{stress}pct"
    failures: list[str] = []

    for name in (observed_name, stress_name):
        res = by_name[name]
        if not res.available:
            failures.append(f"{name}: not available, a taken fill has no recorded half-spread")
        elif not res.positive:
            failures.append(f"{name}: mean or median net result is not above zero")

    # Controls and checks run at the observed spread, the scenario the pass rule is judged on.
    controls: dict[str, Any] = {}
    metrics = None
    mismatches: list[str] = []
    vetoes: list[str] = []
    taken_records = [r for r in records if r.strategy]
    if by_name[observed_name].available:
        observed = recorded_spread(100)
        nets = [net_pnl(r, observed) for r in records]
        taken = [r.strategy for r in records]
        strat_series = [float(n) if t else 0.0 for n, t in zip(nets, taken, strict=True)]

        entry = random_entry_control(nets, taken, n_draws=n_draws, seed=seed)
        controls["random_entry"] = entry.as_mapping()
        if entry.applicable and entry.p_value is not None and entry.p_value > alpha:
            failures.append(f"random-entry p-value {entry.p_value:.4f} is above alpha {alpha}")

        zero = [0.0] * len(records)
        always = [float(n) for n in nets]
        versus = {"stay_flat": zero, "always_enter": always}
        if any(r.rule for r in records):
            versus["baseline_rule"] = [
                float(n) if r.rule else 0.0 for n, r in zip(nets, records, strict=True)
            ]
        intervals = {
            k: paired_block_bootstrap(strat_series, b, k, block=block, n_boot=n_boot, seed=seed)
            for k, b in versus.items()
        }
        controls["intervals"] = {k: v.as_mapping() for k, v in intervals.items()}
        if "baseline_rule" in intervals and not intervals["baseline_rule"].excludes_zero_above:
            failures.append("does not beat the baseline rule: interval includes zero")

        taken_nets = [net_pnl(r, observed) for r in taken_records]
        metrics = recompute_metrics([r.day for r in taken_records], taken_nets)
        reported = spec.get("reported", {})
        if not isinstance(reported, dict):
            raise EvaluationError("reported must be a mapping of metric name to value")
        mismatches = compare_reported(reported, metrics)
        n_fills = sum(len(r.fills) for r in taken_records)
        gross = sum(r.gross_pnl_paise for r in taken_records)
        for msg in (
            check_costs_applied(gross, sum(taken_nets), n_fills),
            check_filter_effective({r.day for r in taken_records}, {r.day for r in records})
            if spec.get("has_filter", False)
            else None,
        ):
            if msg:
                vetoes.append(msg)
    failures += [f"veto: {v}" for v in vetoes] + [f"reported metric: {m}" for m in mismatches]

    return {
        "experiment": spec["experiment"],
        "seed": seed,
        "pass_rule": PASS_RULE,
        "alpha": alpha,
        "sweep": [r.as_mapping() for r in sweep],
        "controls": controls,
        "metrics": metrics.as_mapping() if metrics else None,
        "vetoes": vetoes,
        "reported_mismatches": mismatches,
        "failures": failures,
        "passed": not failures,
    }


def evaluate_file(path: str | Path, out: str | Path | None = None) -> dict[str, Any]:
    try:
        spec = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise EvaluationError(f"cannot read {path}: {exc}") from exc
    report = evaluate(spec)
    if out is not None:
        Path(out).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report
