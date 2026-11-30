import json
import math
import subprocess
from datetime import date

import pytest

from svetrix_lab import vix_average_premium as va
from svetrix_lab.cli import main
from svetrix_lab.experiments import get_experiment
from svetrix_lab.vix_premium import VixPremiumError
from tests.test_vix_premium import make_store, weekdays

FAST = {"block": 21, "n_boot": 300, "tail_share": 0.05}
SCALARS = (int, float, str, bool)


def run(snap, **extra):
    return get_experiment("vix_average_premium")({**FAST, **extra}, 1, snap).metrics


def test_planted_positive_premium_passes(tmp_path):
    m = run(make_store(tmp_path, 0.6))
    assert m["develop.mean"] > 100 and m["develop.ci_low"] > 0
    assert m["develop.years_positive"] == 5 and m["validate.mean"] > 0
    assert m["passes_all_failure_conditions"] is True


def test_planted_negative_premium_fails(tmp_path):
    m = run(make_store(tmp_path, 1.4))
    assert m["develop.mean"] < 0 and m["develop.years_positive"] == 0
    assert m["passes_all_failure_conditions"] is False


def test_no_planted_premium_does_not_pass(tmp_path):
    assert run(make_store(tmp_path, 1.0))["passes_all_failure_conditions"] is False


def test_every_pass_condition_is_required(tmp_path):
    m = run(make_store(tmp_path, 0.6))
    assert m["develop.ci_low_above_zero"] and m["develop.enough_years_positive"]
    assert m["validate.mean_above_zero"]
    flipped = {**m, "validate.mean_above_zero": False}
    assert not (
        flipped["develop.ci_low_above_zero"]
        and flipped["develop.enough_years_positive"]
        and flipped["validate.mean_above_zero"]
    )


def test_known_answer_gap_and_volatility_gap():
    days = weekdays(date(2021, 1, 4), date(2021, 3, 31))
    closes = [100.0] * len(days)
    closes[12:] = [101.0] * (len(days) - 12)  # one 1% jump inside the window of decision day 10
    vix = {d: 20.0 for d in days}
    obs, ends = va.build_observations(days, closes, vix)
    o = next(x for x in obs if x.day == days[10])
    jump = math.log(101 / 100)
    rv = 252 / 21 * jump**2 * 10_000
    assert math.isclose(o.gap, 400 - rv, rel_tol=1e-12)
    assert math.isclose(o.vol_gap, 20 - 100 * math.sqrt(252 / 21 * jump**2), rel_tol=1e-12)
    assert ends[obs.index(o)] == days[10 + va.HORIZON]


def test_purge_keeps_forward_windows_inside_each_window(tmp_path):
    from svetrix_lab.vix_premium import read_inputs

    dates, closes, vix = read_inputs(make_store(tmp_path, 0.6))
    obs, ends = va.build_observations(dates, closes, vix)
    dev, val = va.in_window(obs, ends, va.DEVELOP), va.in_window(obs, ends, va.VALIDATE)
    idx = {d: i for i, d in enumerate(dates)}
    assert all(dates[idx[o.day] + va.HORIZON] <= va.DEVELOP[1] for o in dev)
    assert all(dates[idx[o.day] + va.HORIZON] <= va.VALIDATE[1] for o in val)
    assert not {o.day for o in dev} & {o.day for o in val}


def test_holdout_rows_cannot_change_anything(tmp_path):
    a = run(make_store(tmp_path / "a", 0.6, tail="drop"))
    b = run(make_store(tmp_path / "b", 0.6, tail="junk"))
    c = run(make_store(tmp_path / "c", 0.6, tail="keep"))
    assert a == b == c


def test_a_year_with_no_decisions_is_reported_as_undefined_and_counts_as_not_positive(
    tmp_path, monkeypatch
):
    # A calendar year cannot be blanked from the store without dropping below the 1,000-decision
    # minimum, so a slice for a year the store does not cover forces the same path.
    monkeypatch.setattr(va, "YEARS", (2018, 2021, 2022, 2023, 2024, 2025))
    m = run(make_store(tmp_path, 0.6))
    assert m["develop.year_2018_n"] == 0 and m["develop.year_2018_mean"] == "undefined"
    assert m["develop.years_positive"] == 5  # the five real years are positive, 2018 is not


@pytest.mark.parametrize("bad", [{"nope": 1}, {"block": 0}, {"n_boot": True}, {"tail_share": 0.9}])
def test_bad_params_are_refused(tmp_path, bad):
    with pytest.raises(VixPremiumError):
        get_experiment("vix_average_premium")(bad, 1, make_store(tmp_path, 0.6))


def test_bootstrap_needs_enough_decisions():
    with pytest.raises(VixPremiumError, match="at least"):
        va.bootstrap_mean([1.0] * 10, block=21, n_boot=10, seed=1)


def test_bootstrap_is_deterministic_and_brackets_the_mean():
    import random

    rng = random.Random(3)
    v = [rng.gauss(1.75, 4.0) for _ in range(200)]
    a = va.bootstrap_mean(v, block=8, n_boot=300, seed=2)
    assert a == va.bootstrap_mean(v, block=8, n_boot=300, seed=2)
    assert a[0] < sum(v) / len(v) < a[1]


def _through_the_runner(tmp_path, snap):
    """Register, run and reproduce on the real runner and manifest, as a real run would."""
    (tmp_path / "H-001.yaml").write_text(open("hypotheses/H-001.yaml").read())
    cfg = tmp_path / "E.yaml"
    cfg.write_text(
        "hypothesis_id: H-001\nexperiment: vix_average_premium\nseed: 1\n"
        "params: {block: 21, n_boot: 200, tail_share: 0.05}\n"
        f"data_snapshot: {snap}\ncost_model_version: none\n"
    )
    for args in (
        ["init", "-q"],
        ["add", "."],
        [
            "-c",
            "commit.gpgsign=false",
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.invalid",
            "commit",
            "-qm",
            "x",
        ],
    ):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)
    base = [
        "--registry",
        str(tmp_path / "r.sqlite"),
        "--runs-dir",
        str(tmp_path / "runs"),
        "--repo",
        str(tmp_path),
    ]
    assert main([*base, "hypothesis", "register", str(tmp_path / "H-001.yaml")]) == 0
    assert main([*base, "run", str(cfg)]) == 0
    run_dir = next((tmp_path / "runs").iterdir())
    assert main([*base, "reproduce", str(run_dir)]) == 0
    return json.loads((run_dir / "manifest.json").read_text())["metrics"]


def test_end_to_end_through_runner_manifest_and_reproduce(tmp_path):
    metrics = _through_the_runner(tmp_path, make_store(tmp_path / "s", 0.6))
    assert all(isinstance(v, SCALARS) for v in metrics.values())
    assert "undefined" not in metrics.values()


def test_end_to_end_with_an_empty_year_and_a_falling_vix(tmp_path, monkeypatch):
    monkeypatch.setattr(va, "YEARS", (2018, 2021, 2022, 2023, 2024, 2025))
    snap = make_store(tmp_path / "s", 0.6, validation="falling_vix")
    metrics = _through_the_runner(tmp_path, snap)
    assert metrics["develop.year_2018_mean"] == "undefined"
    assert all(isinstance(v, SCALARS) for v in metrics.values())


@pytest.mark.parametrize(
    "ci_low,years,val_mean,passes,failing",
    [
        (1.0, 5, 1.0, True, None),
        (1.0, 4, 1.0, True, None),  # the boundary: 4 of 5 years is enough
        (1.0, 3, 1.0, False, "develop.enough_years_positive"),
        (0.0, 5, 1.0, False, "develop.ci_low_above_zero"),  # an interval touching zero fails
        (-3.0, 5, 1.0, False, "develop.ci_low_above_zero"),
        (1.0, 5, 0.0, False, "validate.mean_above_zero"),  # a validation mean of exactly 0 fails
        (1.0, 5, -2.0, False, "validate.mean_above_zero"),
    ],
)
def test_each_registered_condition_fails_alone(ci_low, years, val_mean, passes, failing):
    v = va.verdict(ci_low, years, val_mean)
    assert v["passes_all_failure_conditions"] is passes
    if failing:
        assert v[failing] is False
        assert [k for k, x in v.items() if x is False and k != "passes_all_failure_conditions"] == [
            failing
        ]
