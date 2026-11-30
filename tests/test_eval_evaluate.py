import json

import pytest

from svetrix_lab.cli import main
from svetrix_lab.evaluation.evaluate import evaluate
from svetrix_lab.evaluation.records import EvaluationError
from tests.eval_data import edge_spec, fill, record, weekdays


def test_a_real_selection_edge_passes():
    report = evaluate(edge_spec())
    assert report["passed"], report["failures"]
    assert report["controls"]["random_entry"]["p_value"] <= 0.05
    assert report["controls"]["intervals"]["stay_flat"]["excludes_zero_above"]
    assert report["metrics"]["n"] == 20


def test_picking_the_losing_days_fails():
    report = evaluate(edge_spec(take_winners=False))
    assert not report["passed"]
    assert any("not above zero" in f for f in report["failures"])


def test_a_sign_flip_at_the_observed_spread_fails():
    # Gross edge of 150 paise a trade is wiped out by two fills at a 100 paise half-spread.
    recs = [record(d, 150, fills=[fill(spread=100), fill(spread=100)]) for d in weekdays(30)]
    report = evaluate({"experiment": "x", "seed": 1, "records": recs})
    by = {r["name"]: r for r in report["sweep"]}
    assert by["flat_0bps"]["positive"] and not by["recorded_spread"]["positive"]
    assert not report["passed"]


def test_missing_spreads_fail_closed():
    recs = [record(d, 5000, fills=[fill(spread=None)]) for d in weekdays(10)]
    report = evaluate({"experiment": "x", "seed": 1, "records": recs})
    assert not report["passed"]
    assert any("not available" in f for f in report["failures"])


def test_unfiltered_strategy_skips_the_random_entry_control():
    recs = [record(d, 5000) for d in weekdays(20)]
    report = evaluate({"experiment": "x", "seed": 1, "records": recs})
    assert report["controls"]["random_entry"]["applicable"] is False
    assert report["passed"], report["failures"]


def test_noop_filter_and_costless_fills_are_vetoed():
    recs = [record(d, 5000, fills=[fill(value=0, spread=0)]) for d in weekdays(10)]
    report = evaluate({"experiment": "x", "seed": 1, "records": recs, "has_filter": True})
    assert any("costs not applied" in v for v in report["vetoes"])
    assert any("no-op" in v for v in report["vetoes"])
    assert not report["passed"]


def test_baseline_rule_must_be_beaten():
    spec = edge_spec()
    for r in spec["records"]:
        r["rule"] = r["strategy"]  # the rule is identical to the strategy
    report = evaluate(spec)
    assert not report["passed"]
    assert any("baseline rule" in f for f in report["failures"])


def test_a_wrong_reported_metric_fails():
    report = evaluate(edge_spec(reported={"mean_paise": 999999}))
    assert not report["passed"]
    assert any("reported metric" in f for f in report["failures"])


def test_deterministic_for_a_seed():
    assert evaluate(edge_spec()) == evaluate(edge_spec())


@pytest.mark.parametrize(
    "bad",
    [
        {"experiment": "x", "seed": 1},
        {"experiment": "x", "seed": 1, "records": [], "typo": 1},
        {"experiment": "x", "seed": True, "records": []},
    ],
)
def test_malformed_input_is_rejected(bad):
    with pytest.raises(EvaluationError):
        evaluate(bad)


def test_cli_exit_codes_and_report_file(tmp_path, capsys):
    good, bad, out = tmp_path / "good.json", tmp_path / "bad.json", tmp_path / "report.json"
    good.write_text(json.dumps(edge_spec()))
    bad.write_text(json.dumps(edge_spec(take_winners=False)))
    base = ["--registry", str(tmp_path / "r.sqlite")]
    assert main([*base, "evaluate", str(good), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["passed"] is True
    assert main([*base, "evaluate", str(bad)]) == 1
    assert main([*base, "evaluate", str(tmp_path / "missing.json")]) == 2
    text = capsys.readouterr().out
    assert "PASSED: synthetic" in text and "FAILED: synthetic" in text


def test_profitable_but_no_better_than_random_days_fails_on_the_control_alone():
    # Every day is profitable after costs, so the sweep passes. The strategy takes the 20 worst
    # of 60 days, which random entry beats easily, so only the control can reject it.
    recs = [record(d, 1000 + 10 * i, strategy=i < 20) for i, d in enumerate(weekdays(60))]
    report = evaluate({"experiment": "x", "seed": 1, "records": recs})
    by = {r["name"]: r for r in report["sweep"]}
    assert by["recorded_spread"]["positive"] and by["recorded_spread_120pct"]["positive"]
    assert [f for f in report["failures"] if "random-entry" in f]
    assert not report["passed"]
