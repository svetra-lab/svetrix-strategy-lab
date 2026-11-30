import pytest

from svetrix_lab.evaluation.controls import paired_block_bootstrap, random_entry_control
from svetrix_lab.evaluation.records import EvaluationError

POOL = [1000] * 5 + [-100] * 35


def test_random_entry_flags_a_real_selection():
    got = random_entry_control(POOL, [True] * 5 + [False] * 35, n_draws=2000, seed=1)
    assert got.applicable and got.observed_mean == 1000
    assert got.p_value is not None and got.p_value <= 0.01


def test_random_entry_does_not_flag_picking_the_worst_days():
    got = random_entry_control(POOL, [False] * 35 + [True] * 5, n_draws=2000, seed=1)
    assert got.p_value is not None and got.p_value > 0.9


def test_random_entry_is_deterministic_for_a_seed():
    taken = [True] * 5 + [False] * 35
    a = random_entry_control(POOL, taken, n_draws=300, seed=3)
    b = random_entry_control(POOL, taken, n_draws=300, seed=3)
    assert a == b


def test_random_entry_not_applicable_when_every_day_is_taken():
    got = random_entry_control([5, 6, 7], [True] * 3, n_draws=100, seed=1)
    assert not got.applicable and got.p_value is None


def test_random_entry_bad_inputs():
    with pytest.raises(EvaluationError):
        random_entry_control([1, 2], [True], n_draws=10, seed=1)
    with pytest.raises(EvaluationError):
        random_entry_control([1, 2], [False, False], n_draws=10, seed=1)


def test_bootstrap_constant_gain_has_a_zero_width_interval_above_zero():
    got = paired_block_bootstrap([10.0] * 20, [0.0] * 20, "stay_flat", block=5, n_boot=200, seed=1)
    assert got.low == got.high == got.mean_difference == 10.0
    assert got.excludes_zero_above


def test_bootstrap_identical_series_does_not_exclude_zero():
    s = [1.0, -2.0, 3.0, 0.5] * 5
    got = paired_block_bootstrap(s, list(s), "baseline_rule", block=3, n_boot=200, seed=1)
    assert got.low == got.high == 0.0 and not got.excludes_zero_above


def test_bootstrap_noisy_edge_has_a_sensible_interval():
    strat = [3.0, -1.0, 4.0, -2.0, 5.0, 1.0, -1.0, 2.0] * 6
    got = paired_block_bootstrap(
        strat, [0.0] * len(strat), "stay_flat", block=4, n_boot=500, seed=2
    )
    assert got.low < got.mean_difference < got.high


def test_bootstrap_bad_inputs():
    with pytest.raises(EvaluationError):
        paired_block_bootstrap([1.0], [1.0, 2.0], "x", block=1, n_boot=10, seed=1)
    with pytest.raises(EvaluationError):
        paired_block_bootstrap([1.0], [1.0], "x", block=0, n_boot=10, seed=1)
