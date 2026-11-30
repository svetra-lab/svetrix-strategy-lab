import pytest

from svetrix_lab.evaluation.costs import default_scenarios, flat_bps, recorded_spread
from svetrix_lab.evaluation.records import EvaluationError, Fill


def test_flat_bps_known_answer():
    assert flat_bps(20).cost(Fill("sell", 1_000_000, None)) == 2000
    assert flat_bps(0).cost(Fill("sell", 1_000_000, None)) == 0


def test_flat_bps_rounds_half_up():
    assert flat_bps(50).cost(Fill("buy", 100, None)) == 1  # 0.5 rounds up
    assert flat_bps(50).cost(Fill("buy", 99, None)) == 0  # 0.495 rounds down


def test_recorded_spread_scales_and_adds_base():
    fill = Fill("buy", 0, 1000)
    assert recorded_spread(100).cost(fill) == 1000
    assert recorded_spread(120).cost(fill) == 1200
    assert recorded_spread(100, base=lambda f: 50).cost(fill) == 1050


def test_recorded_spread_without_a_spread_is_refused():
    with pytest.raises(EvaluationError):
        recorded_spread(100).cost(Fill("buy", 100, None))


def test_bad_inputs_are_rejected():
    with pytest.raises(EvaluationError):
        flat_bps(-1)
    with pytest.raises(EvaluationError):
        recorded_spread(True)  # type: ignore[arg-type]


def test_default_scenarios_match_the_agenda():
    names = [s.name for s in default_scenarios()]
    assert names == [
        "flat_0bps",
        "flat_10bps",
        "flat_20bps",
        "flat_50bps",
        "recorded_spread",
        "recorded_spread_120pct",
    ]


def test_recorded_spread_adds_the_fills_own_fee():
    fill = Fill("sell", 1_000_000, 1000, fee_paise=250)
    assert recorded_spread(100).cost(fill) == 1250
    assert recorded_spread(120).cost(fill) == 1200 + 250  # only the spread is stressed, not the fee
    assert flat_bps(20).cost(fill) == 2000  # a flat level stands for the whole cost, fee ignored


def test_fee_defaults_to_zero_and_is_validated():
    from svetrix_lab.evaluation.records import parse_fill

    assert parse_fill({"side": "buy", "value_paise": 5, "half_spread_paise": 1}).fee_paise == 0
    assert (
        parse_fill(
            {"side": "buy", "value_paise": 5, "half_spread_paise": 1, "fee_paise": 7}
        ).fee_paise
        == 7
    )
    for bad in (-1, 1.5, True):
        with pytest.raises(EvaluationError):
            parse_fill({"side": "buy", "value_paise": 5, "half_spread_paise": 1, "fee_paise": bad})
