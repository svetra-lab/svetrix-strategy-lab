import math
import random
from datetime import date, timedelta
from pathlib import Path

import polars as pl
import pytest

from svetrix_lab import factor_rotation as fr
from svetrix_lab.experiments import get_experiment


def weekdays(start, end):
    d = start
    while d <= end:
        if d.weekday() < 5:
            yield d
        d += timedelta(days=1)


def write_store(root, drifts, *, until=date(2026, 3, 31), noise=0.004, seed=1):
    """A store with the five series. ``drifts`` maps a series name to a daily drift by date."""
    rng = random.Random(seed)
    days = list(weekdays(date(2019, 1, 1), until))
    noises = [rng.gauss(0, noise) for _ in days]
    for name in (fr.BENCHMARK, *fr.FACTORS):
        level, rows = 1000.0, []
        for d, e in zip(days, noises, strict=True):
            level *= 1 + drifts[name](d) + e
            rows.append((d, level, level))
        folder = root / f"series={name}"
        folder.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(rows, schema=["date", "tri", "net_tri"], orient="row").write_parquet(
            folder / "part.parquet"
        )
    return root


def flat(_d):
    return 0.0003


DRIFTS_MOMENTUM_WINS = {
    fr.BENCHMARK: flat,
    "nifty200-momentum-30-tri": lambda d: 0.0009,
    "nifty100-low-volatility-30-tri": flat,
    "nifty200-quality-30-tri": flat,
    "nifty-alpha-50-tri": flat,
}


def hand_series(n_months=14, levels=None):
    """Month-end only series: one trading day per month, so month ends are every index."""
    dates = [date(2020 + (i // 12), i % 12 + 1, 28) for i in range(n_months)]
    levels = levels or {}
    lv = {name: levels.get(name, [100.0] * n_months) for name in (fr.BENCHMARK, *fr.FACTORS)}
    rets = {n: [0.0, *[v[i] / v[i - 1] - 1 for i in range(1, n_months)]] for n, v in lv.items()}
    return fr.Series(dates, rets, lv)


def test_month_end_indices_pick_the_last_trading_day_of_each_month():
    days = [
        date(2021, 1, 28),
        date(2021, 1, 29),
        date(2021, 2, 1),
        date(2021, 2, 26),
        date(2021, 3, 1),
    ]
    assert fr.month_end_indices(days) == [1, 3, 4]


def test_choose_takes_the_best_over_the_l_minus_1_window_and_skips_the_latest_month():
    n = 14
    mom = [100.0] * n
    for i in range(n):
        mom[i] = 100.0 + (i if i < 13 else 50)  # a jump in the very last month only
    qual = [100.0 + 2 * i for i in range(n)]
    data = hand_series(n, {"nifty200-momentum-30-tri": mom, "nifty200-quality-30-tri": qual})
    month_ends = fr.month_end_indices(data.dates)
    assert month_ends == list(range(n))
    # Decision at k=13 with lookback 6 uses level[12] / level[7]; the last-month jump is skipped.
    assert fr.choose(data, month_ends, 13, 6) == "nifty200-quality-30-tri"
    assert fr.choose(data, month_ends, 3, 6) is None  # not enough history


def test_all_negative_means_cash_and_ties_go_to_the_first_index():
    n = 14
    down = {f: [100.0 - i for i in range(n)] for f in fr.FACTORS}
    data = hand_series(n, down)
    assert fr.choose(data, list(range(n)), 13, 6) == fr.CASH
    flat_data = hand_series(n)
    assert fr.choose(flat_data, list(range(n)), 13, 6) == fr.FACTORS[0]  # all zero: not negative


def test_a_decision_switches_one_day_after_the_month_end_never_on_it():
    days = list(weekdays(date(2019, 1, 1), date(2021, 6, 30)))
    data = fr.Series(
        days,
        {n: [0.0] * len(days) for n in (fr.BENCHMARK, *fr.FACTORS)},
        {
            n: [100.0 + i * (0.1 if n == fr.FACTORS[1] else 0.0) for i in range(len(days))]
            for n in (fr.BENCHMARK, *fr.FACTORS)
        },
    )
    month_ends = fr.month_end_indices(days)
    held = fr.positions(data, 6)
    k = next(k for k in range(7, len(month_ends)) if fr.choose(data, month_ends, k, 6) is not None)
    me = month_ends[k]
    assert held[me] != fr.FACTORS[1] or held[me] == held[me - 1]
    assert held[me + 1] == fr.FACTORS[1]
    assert fr.positions(data, 6, shift=1)[me + 1] == held[me]  # one day later with the stress
    assert fr.positions(data, 6, shift=1)[me + 2] == fr.FACTORS[1]


def test_order_cost_known_answer():
    brokerage = 20 * 1.18 / 100_000
    assert fr.order_cost(True, fr.SLIPPAGE) == pytest.approx(0.0010 + 0.0005 + brokerage + 0.00015)
    assert fr.order_cost(False, fr.SLIPPAGE) == pytest.approx(0.0010 + 0.0005 + brokerage)


def test_a_switch_earns_the_old_holding_that_day_and_pays_a_sell_and_a_buy():
    days = [date(2021, 1, 4) + timedelta(days=i) for i in range(4)]
    a, b = fr.FACTORS[0], fr.FACTORS[1]
    rets = {n: [0.0, 0.01, 0.02, 0.03] for n in (fr.BENCHMARK, *fr.FACTORS)}
    rets[b] = [0.0, 0.5, 0.5, 0.5]
    data = fr.Series(days, rets, {})
    held = [a, a, b, b]
    out = fr.daily_returns(data, held, 0.0)
    drag = fr.FACTOR_DRAG / fr.YEAR
    assert out[1] == pytest.approx(0.01 - drag)
    assert out[2] == pytest.approx(
        0.02 - drag - fr.order_cost(False, fr.SLIPPAGE) - fr.order_cost(True, fr.SLIPPAGE)
    )
    assert out[3] == pytest.approx(0.5 - drag)  # now holding b, no cost
    assert fr.daily_returns(data, held, 0.0, fr.STRESS_SLIPPAGE)[2] < out[2]


def test_the_cash_proxy_earns_the_assumed_rate_and_pays_no_drag():
    days = [date(2021, 1, 4) + timedelta(days=i) for i in range(3)]
    rets = {n: [0.0, 0.01, 0.01] for n in (fr.BENCHMARK, *fr.FACTORS)}
    data = fr.Series(days, rets, {})
    out = fr.daily_returns(data, [fr.CASH, fr.CASH, fr.CASH], 0.0002)
    assert out[1:] == [0.0002, 0.0002]


def test_statistics_helpers():
    assert fr.max_drawdown([0.1, -0.5, 0.2]) == pytest.approx(0.5)
    assert fr.annual_return([0.0] * 252) == pytest.approx(0.0)
    assert fr.annual_return([0.001] * 252) == pytest.approx(1.001**252 - 1)
    assert fr.sharpe([0.01, 0.01, 0.01]) == 0.0  # no variance
    assert fr.sharpe([0.01, -0.01]) == 0.0


def test_the_store_loader_drops_the_hold_out_and_rejects_a_gap(tmp_path):
    store = write_store(tmp_path, DRIFTS_MOMENTUM_WINS)
    data = fr.read_inputs(store)
    assert data.dates[-1] <= fr.LAST_ALLOWED and data.dates[-1] == date(2025, 12, 31)
    folder = store / f"series={fr.FACTORS[2]}"
    frame = pl.read_parquet(folder / "part.parquet").filter(pl.col("date") != date(2022, 5, 4))
    frame.write_parquet(folder / "part.parquet")
    with pytest.raises(fr.FactorRotationError, match="no usable value"):
        fr.read_inputs(store)


def test_run_end_to_end_a_persistent_winner_beats_the_benchmark(tmp_path):
    store = write_store(tmp_path, DRIFTS_MOMENTUM_WINS)
    result = get_experiment("factor_rotation")({"lookback": 6}, 11, store)
    m = result.metrics
    assert m["is_primary_rule"] is True and m["costs_are_assumed"] is True
    assert m["develop.days_in.nifty200-momentum-30-tri"] > 0.9 * m["develop.n_days"]
    assert m["develop.rotation.sharpe"] > m["develop.benchmark.sharpe"]
    assert m["develop.sharpe_above_benchmark"] is True
    assert (
        m["stress.shifted_decision_keeps_sign"] is True
        and m["stress.higher_slippage_keeps_sign"] is True
    )
    assert m["develop.dsr_at_4_trials"] is not None and "develop.trial_sharpes_daily" in m
    assert m["develop.switches"] <= 4


def test_run_with_no_signal_does_not_pass(tmp_path):
    drifts = {n: flat for n in (fr.BENCHMARK, *fr.FACTORS)}
    store = write_store(tmp_path, drifts, seed=5)
    result = get_experiment("factor_rotation")({"lookback": 6}, 11, store)
    assert result.metrics["passes_all_failure_conditions"] is False
    assert result.metrics["develop.rotation.max_drawdown_percent"] >= 0


def test_all_four_lookbacks_run_and_a_bad_one_does_not(tmp_path):
    store = write_store(tmp_path, DRIFTS_MOMENTUM_WINS)
    for lb in fr.LOOKBACKS:
        assert (
            get_experiment("factor_rotation")({"lookback": lb}, 11, store).metrics["lookback"] == lb
        )
    assert any("lookback" in p for p in fr.preflight({"lookback": 5}, 1, store))
    assert any("unknown" in p for p in fr.preflight({"lookback": 6, "x": 1}, 1, store))
    assert any(
        "cash_annual_percent" in p
        for p in fr.preflight({"lookback": 6, "cash_annual_percent": 40}, 1, store)
    )
    assert fr.preflight({"lookback": 6}, 1, store) == []
    assert any("cannot read" in p for p in fr.preflight({"lookback": 6}, 1, tmp_path / "nowhere"))


def test_the_shipped_configs_match_the_registered_hypothesis_and_lookbacks():
    from svetrix_lab.formats import load_experiment_config, load_hypothesis

    root = Path(__file__).resolve().parent.parent
    assert load_hypothesis(root / "hypotheses" / "H-011.yaml").id == "H-011"
    lookbacks = []
    for name in ("E-011-a", "E-011-b", "E-011-c", "E-011-d"):
        cfg = load_experiment_config(root / "experiments" / f"{name}.yaml")
        assert cfg.hypothesis_id == "H-011" and cfg.experiment == "factor_rotation"
        lookbacks.append(fr._check_params(cfg.params)["lookback"])
    assert lookbacks == [3, 6, 9, 12]
    assert math.isclose(fr.STRESS_SLIPPAGE, fr.SLIPPAGE * 1.2)
