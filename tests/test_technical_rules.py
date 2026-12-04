import random
from datetime import date, timedelta
from pathlib import Path

import polars as pl
import pytest

from svetrix_lab import factor_rotation as fr
from svetrix_lab import technical_rules as tr
from svetrix_lab.experiments import get_experiment


def weekdays(start, end):
    d = start
    while d <= end:
        if d.weekday() < 5:
            yield d
        d += timedelta(days=1)


def write_store(root, drift, *, noise=0.006, seed=3, until=date(2026, 3, 31), tri_days=None):
    rng = random.Random(seed)
    days = list(weekdays(date(2019, 1, 1), until))
    level, rows = 10_000.0, []
    for d in days:
        level *= 1 + drift(d) + rng.gauss(0, noise)
        rows.append((d, level, level * 1.002, level * 0.998, level))
    px = root / "series=nifty50-price"
    px.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows, schema=["date", "open", "high", "low", "close"], orient="row").write_parquet(
        px / "part.parquet"
    )
    tri = root / "series=nifty50-tri"
    tri.mkdir(parents=True, exist_ok=True)
    keep = rows if tri_days is None else rows[:tri_days]
    pl.DataFrame({"date": [r[0] for r in keep], "tri": [r[4] for r in keep]}).write_parquet(
        tri / "part.parquet"
    )
    return root


def hand_bars(close, high=None, low=None, returns=None):
    n = len(close)
    days = [date(2021, 1, 1) + timedelta(days=i) for i in range(n)]
    return tr.Bars(days, high or close, low or close, close, returns or [0.0] * n)


def test_rule_t_compares_the_close_with_the_200_day_average_including_today():
    close = [100.0] * 199 + [101.0, 90.0]
    out = tr.signals(hand_bars(close), "T")
    assert out[198] is False and out[199] is True and out[200] is False
    assert not any(out[:199])  # not enough history


def test_rule_m_uses_the_252_day_return():
    close = [100.0] * 252 + [100.0, 100.5]
    out = tr.signals(hand_bars(close), "M")
    assert out[252] is False and out[253] is True and not any(out[:252])


def test_rule_b_enters_on_a_20_day_high_and_leaves_on_a_10_day_low_and_keeps_state():
    close = [100.0] * 20 + [101.0, 100.5, 100.5] + [100.5] * 8 + [95.0, 100.0]
    out = tr.signals(hand_bars(close), "B")
    assert out[19] is False and out[20] is True  # above the previous 20 highs
    assert out[22] is True  # kept
    exit_day = close.index(95.0)
    assert out[exit_day] is False and out[exit_day + 1] is False


def test_signals_use_nothing_after_the_decision_day():
    rng = random.Random(7)
    close = [100.0]
    for _ in range(400):
        close.append(close[-1] * (1 + rng.gauss(0, 0.01)))
    for rule in tr.RULES:
        full = tr.signals(hand_bars(close), rule)
        cut = tr.signals(hand_bars(close[:300]), rule)
        assert full[:300] == cut


def test_the_position_starts_the_day_after_the_signal_and_the_stress_adds_a_day():
    signal = [False, True, True, False, False]
    assert tr.positions(signal) == [False, False, True, True, False]
    assert tr.positions(signal, shift=1) == [False, False, False, True, True]


def test_costs_are_paid_only_when_the_index_is_bought_or_sold():
    bars = hand_bars([100.0] * 4, returns=[0.0, 0.01, 0.02, 0.03])
    cash = (1 + tr.CASH_ANNUAL) ** (1 / fr.YEAR) - 1
    out = tr.daily_returns(bars, [False, True, True, False])
    drag = tr.HELD_DRAG / fr.YEAR
    assert out[1] == pytest.approx(cash - fr.order_cost(True, fr.SLIPPAGE))  # bought at close 1
    assert out[2] == pytest.approx(0.02 - drag)  # first day earning the index
    assert out[3] == pytest.approx(0.03 - drag - fr.order_cost(False, fr.SLIPPAGE))
    assert tr.daily_returns(bars, [False] * 4)[1:] == [cash] * 3


def test_the_benchmark_pays_one_purchase_and_the_drag():
    bars = hand_bars([100.0] * 3, returns=[0.0, 0.01, 0.01])
    out = tr.benchmark_returns(bars, 1)
    assert out[1] == pytest.approx(0.01 - tr.HELD_DRAG / fr.YEAR - fr.order_cost(True, fr.SLIPPAGE))
    assert out[2] == pytest.approx(0.01 - tr.HELD_DRAG / fr.YEAR)


def test_the_loader_drops_the_hold_out_and_checks_the_calendar(tmp_path):
    store = write_store(tmp_path, lambda d: 0.0005)
    assert tr.read_inputs(store).dates[-1] == date(2025, 12, 31)
    short = write_store(tmp_path / "short", lambda d: 0.0005, tri_days=900)
    with pytest.raises(tr.TechnicalRulesError, match="different days"):
        tr.read_inputs(short)
    with pytest.raises(tr.TechnicalRulesError, match="cannot read"):
        tr.read_inputs(tmp_path / "nowhere")


def crash_in_2022(d):
    """Rises, then a long steady fall in 2022 that a trend rule can step out of, then rises."""
    return -0.0025 if d.year == 2022 else 0.0008


@pytest.mark.parametrize("rule", tr.RULES)
def test_a_trend_rule_cuts_the_drawdown_of_a_long_fall(tmp_path, rule):
    store = write_store(tmp_path, crash_in_2022, noise=0.003)
    m = get_experiment("technical_rules")({"rule": rule}, 4, store).metrics
    assert m["develop.rule.max_drawdown_percent"] < m["develop.benchmark.max_drawdown_percent"]
    assert m["costs_are_assumed"] is True and 0 < m["develop.days_invested_percent"] < 100
    assert "develop.dsr_at_3_trials" in m and "stress.shifted_signal_keeps_sign" in m
    assert m["passes_all_failure_conditions"] == all(
        v
        for k, v in m.items()
        if k.startswith(
            (
                "develop.sharpe_above",
                "validate.sharpe_above",
                "develop.drawdown_within",
                "develop.return_above",
                "stress.",
                "develop.dsr_at_least",
            )
        )
    )


def test_a_steady_rise_with_no_edge_does_not_pass(tmp_path):
    store = write_store(tmp_path, lambda d: 0.0006)
    m = get_experiment("technical_rules")({"rule": "T"}, 4, store).metrics
    assert m["passes_all_failure_conditions"] is False


def test_params_preflight_and_shipped_configs(tmp_path):
    from svetrix_lab.formats import load_experiment_config, load_hypothesis

    store = write_store(tmp_path, lambda d: 0.0005)
    assert tr.preflight({"rule": "T"}, 4, store) == []
    assert any("rule" in p for p in tr.preflight({"rule": "X"}, 4, store))
    assert any("unknown" in p for p in tr.preflight({"rule": "T", "n": 1}, 4, store))
    assert any("cannot read" in p for p in tr.preflight({"rule": "T"}, 4, tmp_path / "no"))
    root = Path(__file__).resolve().parent.parent
    assert load_hypothesis(root / "hypotheses" / "H-004.yaml").id == "H-004"
    rules = []
    for name in ("E-004-a", "E-004-b", "E-004-c"):
        cfg = load_experiment_config(root / "experiments" / f"{name}.yaml")
        assert cfg.hypothesis_id == "H-004" and cfg.experiment == "technical_rules"
        rules.append(tr._check_params(cfg.params)["rule"])
    assert rules == ["T", "B", "M"]
