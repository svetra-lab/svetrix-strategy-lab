from datetime import date

import pytest

from svetrix_lab.evaluation.costs import default_scenarios
from svetrix_lab.evaluation.records import EvaluationError, parse_records
from svetrix_lab.evaluation.sweep import run_sweep
from tests.eval_data import fill, record


def _three():
    days = [date(2026, 1, 5), date(2026, 1, 6), date(2026, 1, 7)]
    return parse_records([record(d, g) for d, g in zip(days, [10000, -2000, 6000], strict=True)])


def test_sweep_known_answers():
    by = {r.name: r for r in run_sweep(_three(), default_scenarios())}
    assert by["flat_0bps"].total_paise == 14000
    # 20 bps on 1,000,000 is 2000 per fill, two fills a trade: nets 6000, -6000, 2000
    assert by["flat_20bps"].total_paise == 2000
    assert by["flat_20bps"].median_paise == 2000
    assert by["flat_20bps"].positive
    # recorded spread is 100 a fill: nets 9800, -2200, 5800
    assert by["recorded_spread"].total_paise == 13400
    assert by["recorded_spread_120pct"].total_paise == 13400 - 3 * 2 * 20


def test_a_high_cost_level_turns_the_result_negative():
    by = {r.name: r for r in run_sweep(_three(), default_scenarios(flat=(0, 50)))}
    assert not by["flat_50bps"].positive


def test_missing_spread_makes_the_spread_scenarios_unavailable_never_a_pass():
    recs = parse_records([record(date(2026, 1, 5), 5000, fills=[fill(spread=None)])])
    by = {r.name: r for r in run_sweep(recs, default_scenarios())}
    assert not by["recorded_spread"].available and not by["recorded_spread"].positive
    assert by["flat_0bps"].available


def test_no_taken_records_is_an_error():
    recs = parse_records([record(date(2026, 1, 5), 5000, strategy=False)])
    with pytest.raises(EvaluationError):
        run_sweep(recs, default_scenarios())


def test_duplicate_days_and_bad_fields_are_rejected():
    d = date(2026, 1, 5)
    with pytest.raises(EvaluationError):
        parse_records([record(d, 1), record(d, 2)])
    with pytest.raises(EvaluationError):
        parse_records([{**record(d, 1), "gross_pnl_paise": 1.5}])
    with pytest.raises(EvaluationError):
        parse_records([{**record(d, 1), "extra": 1}])
    with pytest.raises(EvaluationError):
        parse_records([record(d, 1, fills=[])])
