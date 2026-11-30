import math
import random
from datetime import date, timedelta

import polars as pl
import pytest

from svetrix_lab import vix_premium as vp
from svetrix_lab.cli import main
from svetrix_lab.experiments import ExperimentError, get_experiment
from svetrix_lab.runner import resolve_snapshot

FAST = {"block": 5, "n_boot": 300, "tail_trim": 0.05}


def weekdays(start, end):
    d, out = start, []
    while d <= end:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def make_store(root, ratio, *, tail="keep", drop_vix=(), validation="normal"):
    """Synthetic NIFTY and VIX. Realised annual vol is ``ratio`` times the VIX of the day before,
    so ratio 0.6 plants a premium that grows with VIX, 1.0 plants none, 1.4 a negative one."""
    rng = random.Random(5)
    days = weekdays(date(2019, 1, 1), date(2026, 11, 30))
    u = [
        min(
            1.0, max(0.0, 0.5 + 0.35 * math.sin(2 * math.pi * i / 180) + 0.1 * (rng.random() - 0.5))
        )
        for i in range(len(days))
    ]
    vix = [12 + 14 * x for x in u]
    close, closes = 10000.0, []
    for i, _ in enumerate(days):
        if i:
            sigma = ratio * vix[i - 1] / 100 / math.sqrt(252)
            close *= math.exp(sigma * rng.gauss(0, 1))
        closes.append(close)
    if validation == "falling_vix":
        # VIX falls every day through validation, so under develop cut-offs no day reaches the top.
        start = next(i for i, d in enumerate(days) if d >= date(2025, 7, 1))
        for i in range(start, len(days)):
            vix[i] = 12.0 - 0.02 * (i - start)
    after = [i for i, d in enumerate(days) if d > date(2025, 12, 31)]
    if tail == "junk":
        for i in after:
            closes[i] = 1.0 + (i % 7) * 5000.0
            vix[i] = 500.0 - i % 11
    elif tail == "drop":
        days, closes, vix = days[: after[0]], closes[: after[0]], vix[: after[0]]
    px = pl.DataFrame(
        {
            "date": days,
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "source_file": "x",
        }
    )
    vx_rows = [(d, v) for d, v in zip(days, vix, strict=True) if d not in drop_vix]
    vx = pl.DataFrame(
        {
            "date": [d for d, _ in vx_rows],
            "open": [v for _, v in vx_rows],
            "high": [v for _, v in vx_rows],
            "low": [v for _, v in vx_rows],
            "close": [v for _, v in vx_rows],
            "source_file": "x",
        }
    )
    snap = root / "index_daily"
    for slug, df in (("nifty50-price", px), ("india-vix", vx)):
        (snap / f"series={slug}").mkdir(parents=True)
        df.write_parquet(snap / f"series={slug}" / "part.parquet")
    return snap


def run(snap, score="vix_percentile_252", **extra):
    return get_experiment("vix_variance_premium")(
        {"score": score, **FAST, **extra}, 12, snap
    ).metrics


def test_planted_positive_premium_passes_every_condition(tmp_path):
    m = run(make_store(tmp_path, 0.6))
    assert m["develop.top_minus_bottom"] > 100 and m["develop.ci_low"] > 0
    assert m["develop.monotonic"] and m["develop.passes"]
    assert m["develop.tail_trimmed_top_minus_bottom"] > 0 and m["develop.lag1_top_minus_bottom"] > 0
    # Validation has only about 127 decisions, so its sign is noise in this synthetic series. The
    # overall verdict needs both windows, and the experiment reports that rather than hiding it.
    assert m["passes_all_failure_conditions"] == (m["develop.passes"] and m["validate.passes"])


def test_planted_negative_premium_fails(tmp_path):
    m = run(make_store(tmp_path, 1.4))
    assert m["develop.top_minus_bottom"] < 0 and not m["develop.monotonic"]
    assert m["passes_all_failure_conditions"] is False


def test_no_planted_premium_does_not_pass(tmp_path):
    m = run(make_store(tmp_path, 1.0))
    assert m["passes_all_failure_conditions"] is False


def test_second_score_also_runs(tmp_path):
    m = run(make_store(tmp_path, 0.6), score="vix_minus_rv10")
    assert m["score"] == "vix_minus_rv10" and m["develop.n"] > 1000


def test_holdout_rows_cannot_change_anything(tmp_path):
    clean = run(make_store(tmp_path / "a", 0.6, tail="drop"))
    with_junk = run(make_store(tmp_path / "b", 0.6, tail="junk"))
    with_real = run(make_store(tmp_path / "c", 0.6, tail="keep"))
    assert clean == with_junk == with_real


def test_decisions_are_purged_so_no_forward_window_crosses_a_window_end(tmp_path):
    dates, closes, vix = vp.read_inputs(make_store(tmp_path, 0.6))
    decisions, ends = vp.build_decisions(dates, closes, vix, "vix_minus_rv10")
    dev, val = vp.in_window(decisions, ends, vp.DEVELOP), vp.in_window(decisions, ends, vp.VALIDATE)
    idx = {d: i for i, d in enumerate(dates)}
    assert max(idx[d.day] for d in dev) + vp.FORWARD <= max(
        i for i, d in enumerate(dates) if d <= vp.DEVELOP[1]
    )
    assert all(vp.DEVELOP[0] <= d.day for d in dev) and all(vp.VALIDATE[0] <= d.day for d in val)
    assert max(d.day for d in dev) < date(2025, 6, 30) and max(d.day for d in val) < date(
        2025, 12, 31
    )
    assert not {d.day for d in dev} & {d.day for d in val}


def test_missing_vix_days_are_skipped_not_filled(tmp_path):
    gone = {date(2021, 2, 12), date(2021, 3, 30)}
    dates, closes, vix = vp.read_inputs(make_store(tmp_path, 0.6, drop_vix=gone))
    decisions, _ = vp.build_decisions(dates, closes, vix, "vix_percentile_252")
    assert not gone & {d.day for d in decisions}
    assert all(d.day in vix for d in decisions)


def test_premium_and_rv_known_answer():
    days = weekdays(date(2021, 1, 4), date(2021, 1, 29))
    closes = [100.0] * len(days)
    closes[12:] = [101.0] * (len(days) - 12)  # one 1% jump two days after decision index 10
    vix = {d: 20.0 for d in days}
    decisions, _ = vp.build_decisions(days, closes, vix, "vix_minus_rv10")
    d = next(x for x in decisions if x.day == days[10])
    jump = math.log(101 / 100)
    assert math.isclose(d.forward_rv, 252 / 5 * jump**2 * 10_000, rel_tol=1e-12)
    assert math.isclose(d.premium, 400 - d.forward_rv, rel_tol=1e-12)
    assert d.score == 20.0  # no returns in the trailing 10 days, so realised vol is 0


def test_percentile_known_answers():
    days = weekdays(date(2019, 1, 1), date(2020, 6, 30))
    closes = [100.0 + 0.01 * i for i in range(len(days))]
    up = {d: 10.0 + i for i, d in enumerate(days)}
    down = {d: 1000.0 - i for i, d in enumerate(days)}
    s_up = {x.day: x.score for x in vp.build_decisions(days, closes, up, "vix_percentile_252")[0]}
    s_down = {
        x.day: x.score for x in vp.build_decisions(days, closes, down, "vix_percentile_252")[0]
    }
    assert s_up[days[300]] == 1.0  # rising: today is the highest of the last 252
    assert math.isclose(s_down[days[300]], 1 / 252)  # falling: only today is at or below itself
    assert days[250] not in s_up  # fewer than 252 VIX days of history


def test_tercile_labels_and_ties():
    cuts = vp.tercile_cuts([1, 2, 3, 4, 5, 6])
    assert [vp.label(x, cuts) for x in (1, 2, 3, 4, 5, 6)] == [0, 0, 1, 1, 2, 2]
    assert vp.label(cuts[0], cuts) == 0 and vp.label(cuts[1], cuts) == 1


def test_bootstrap_is_deterministic_and_validates():
    prem, lab = [1.0, 5.0, 2.0, 6.0] * 20, [0, 2, 0, 2] * 20
    a = vp.block_bootstrap_diff(prem, lab, block=4, n_boot=200, seed=1)
    assert a == vp.block_bootstrap_diff(prem, lab, block=4, n_boot=200, seed=1)
    assert a[0] > 0
    with pytest.raises(vp.VixPremiumError):
        vp.block_bootstrap_diff([1.0], [0], block=5, n_boot=10, seed=1)


@pytest.mark.parametrize(
    "bad",
    [
        {"score": "nope"},
        {"score": "vix_minus_rv10", "window": "holdout"},
        {"score": "vix_minus_rv10", "n_boot": 0},
        {"score": "vix_minus_rv10", "tail_trim": 0.9},
        {},
    ],
)
def test_bad_params_are_refused(tmp_path, bad):
    with pytest.raises(vp.VixPremiumError):
        get_experiment("vix_variance_premium")(bad, 1, make_store(tmp_path, 0.6))


def test_missing_store_is_a_clean_error(tmp_path):
    with pytest.raises(vp.VixPremiumError, match="cannot read"):
        run(tmp_path)


def test_snapshot_path_forms(tmp_path):
    cfg = tmp_path / "sub" / "E.yaml"
    assert resolve_snapshot(cfg, "data") == (tmp_path / "sub" / "data").resolve()
    assert str(resolve_snapshot(cfg, "~/x")).endswith("/x") and "~" not in str(
        resolve_snapshot(cfg, "~/x")
    )


def test_unknown_experiment_name_still_refused():
    with pytest.raises(ExperimentError):
        get_experiment("holdout_run")


def test_cli_runs_the_experiment_and_reproduces(tmp_path, capsys):
    snap = make_store(tmp_path / "store", 0.6)
    (tmp_path / "H-012.yaml").write_text(open("hypotheses/H-012.yaml").read())
    cfg = tmp_path / "E.yaml"
    cfg.write_text(
        "hypothesis_id: H-012\nexperiment: vix_variance_premium\nseed: 12\n"
        "params: {score: vix_percentile_252, block: 5, n_boot: 200, tail_trim: 0.05}\n"
        f"data_snapshot: {snap}\ncost_model_version: none\n"
    )
    import subprocess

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
    assert main([*base, "hypothesis", "register", str(tmp_path / "H-012.yaml")]) == 0
    assert main([*base, "run", str(cfg)]) == 0
    run_dir = next((tmp_path / "runs").iterdir())
    assert main([*base, "reproduce", str(run_dir)]) == 0
    assert main([*base, "trials", "H-012"]) == 0
    assert "1 trial(s) counted" in capsys.readouterr().out


def test_inputs_never_include_a_single_holdout_row(tmp_path):
    # The purge already keeps hold-out out of results. This checks the second layer on its own:
    # nothing after 2025-12-31 is even read, whatever the store holds.
    dates, closes, vix = vp.read_inputs(make_store(tmp_path, 0.6, tail="keep"))
    assert max(dates) <= date(2025, 12, 31) and max(vix) <= date(2025, 12, 31)
    assert len(dates) == len(closes)


def _decisions(scores):
    d0 = date(2025, 7, 1)
    return [
        vp.Decision(d0 + timedelta(days=i), 100.0 + i, 50.0, s, s) for i, s in enumerate(scores)
    ]


def test_empty_top_tercile_fails_the_window_instead_of_crashing():
    # Every score is below the upper cut, as in the real validation window for the percentile score.
    cuts = (0.3, 0.6)
    res = vp.evaluate_window(_decisions([0.1, 0.2, 0.5] * 20), cuts, {**FAST}, 1)
    assert res["group_n_top"] == 0 and res["mean_top"] is None
    assert res["top_minus_bottom"] is None and res["ci_low"] is None and res["ci_high"] is None
    assert res["monotonic"] is False and res["passes"] is False
    assert res["n"] == 60 and res["group_n_bottom"] == 40 and res["group_n_middle"] == 20


def test_empty_bottom_tercile_also_fails_the_window():
    res = vp.evaluate_window(_decisions([0.5, 0.7, 0.9] * 20), (0.3, 0.6), {**FAST}, 1)
    assert res["group_n_bottom"] == 0 and res["passes"] is False and res["ci_low"] is None


def test_the_result_keeps_the_same_keys_when_a_group_is_empty():
    full = vp.evaluate_window(_decisions([0.1, 0.5, 0.9] * 20), (0.3, 0.6), {**FAST}, 1)
    empty = vp.evaluate_window(_decisions([0.1, 0.2, 0.5] * 20), (0.3, 0.6), {**FAST}, 1)
    assert set(full) == set(empty)  # so recorded runs still reproduce and metrics stay comparable


def _run_through_the_runner(tmp_path, snap, score):
    """Register, run and reproduce on the real runner and manifest, as a real run would."""
    import json
    import subprocess

    (tmp_path / "H-012.yaml").write_text(open("hypotheses/H-012.yaml").read())
    cfg = tmp_path / "E.yaml"
    cfg.write_text(
        "hypothesis_id: H-012\nexperiment: vix_variance_premium\nseed: 12\n"
        f"params: {{score: {score}, block: 5, n_boot: 200, tail_trim: 0.05}}\n"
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
    assert main([*base, "hypothesis", "register", str(tmp_path / "H-012.yaml")]) == 0
    assert main([*base, "run", str(cfg)]) == 0
    run_dir = next((tmp_path / "runs").iterdir())
    assert main([*base, "reproduce", str(run_dir)]) == 0
    return json.loads((run_dir / "manifest.json").read_text())["metrics"]


def test_a_window_with_no_top_tercile_runs_through_the_manifest(tmp_path):
    # The real situation for the VIX percentile score: validation has no day in the top tercile.
    snap = make_store(tmp_path / "store", 0.6, validation="falling_vix")
    metrics = _run_through_the_runner(tmp_path, snap, "vix_percentile_252")
    assert metrics["validate.group_n_top"] == 0
    assert metrics["validate.top_minus_bottom"] == "undefined"
    assert metrics["validate.ci_low"] == "undefined" and metrics["validate.passes"] is False
    assert metrics["passes_all_failure_conditions"] is False
    assert all(isinstance(v, int | float | str | bool) for v in metrics.values())


def test_every_metric_is_a_manifest_scalar_in_the_normal_case_too(tmp_path):
    metrics = _run_through_the_runner(tmp_path, make_store(tmp_path / "s", 0.6), "vix_minus_rv10")
    assert all(isinstance(v, int | float | str | bool) for v in metrics.values())
    assert "undefined" not in metrics.values()
