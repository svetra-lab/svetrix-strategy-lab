import json
import random
from datetime import date, timedelta
from pathlib import Path

import polars as pl
import pytest

from svetrix_lab import factor_rotation as fr
from svetrix_lab import mix_snapshot as ms
from svetrix_lab import static_mix as sm
from svetrix_lab.cli import main
from svetrix_lab.experiments import get_experiment

HEADER = '"Symbol  ","Series  ","Date  ","Prev Close  ","Close Price  "\n'


def weekdays(start, end):
    d = start
    while d <= end:
        if d.weekday() < 5:
            yield d
        d += timedelta(days=1)


def write_inputs(tmp_path, *, gold_drift=0.0004, nifty_drift=0.0004, seed=2, jump=None):
    """Raw gold CSVs (pre-split days at 100 times the price) and an index store, to March 2026."""
    rng = random.Random(seed)
    days = list(weekdays(date(2019, 1, 1), date(2026, 3, 31)))
    gold, nifty, g, n = {}, {}, 30.0, 10_000.0
    for d in days:
        z = rng.gauss(0, 0.006)
        g *= 1 + gold_drift - 0.3 * z + rng.gauss(0, 0.004)
        n *= 1 + nifty_drift + z + rng.gauss(0, 0.004)
        if d == jump:
            g *= 1.3
        gold[d], nifty[d] = round(g, 4), n
    folder = tmp_path / "gold"
    folder.mkdir(parents=True)
    for year in range(2019, 2027):
        lines = [HEADER]
        for d in reversed([d for d in days if d.year == year]):
            price = gold[d] * (100 if d < date(2019, 12, 19) else 1)
            lines.append(f'"GOLDBEES","EQ","{d:%d-%b-%Y}","1.00","{price:,.4f}"\n')
        name = f"01-01-{year}-TO-31-12-{year}-GOLDBEES-EQ-N.csv"
        (folder / name).write_text("﻿" + "".join(lines), encoding="utf-8")
    store = tmp_path / "store" / "series=nifty50-tri"
    store.mkdir(parents=True)
    pl.DataFrame({"date": days, "tri": [nifty[d] for d in days]}).write_parquet(
        store / "part.parquet"
    )
    return folder, tmp_path / "store", gold


def snapshot(tmp_path, **kw):
    folder, store, _ = write_inputs(tmp_path, **kw)
    ms.prepare(folder, store, tmp_path / "snap")
    return tmp_path / "snap"


def test_the_snapshot_never_opens_a_later_year_and_adjusts_the_split(tmp_path):
    folder, store, gold = write_inputs(tmp_path)
    late = folder / "01-01-2026-TO-31-12-2026-GOLDBEES-EQ-N.csv"
    late.write_bytes(b"\xff\xfe not text at all")  # would fail if it were read
    report = ms.prepare(folder, store, tmp_path / "snap")
    assert report["files_not_opened"] == [late.name] and report["last"] == "2025-12-31"
    frame = pl.read_parquet(tmp_path / "snap" / "series=gold" / "part.parquet")
    values = dict(zip(frame["date"], frame["close"], strict=True))
    assert values[date(2019, 12, 18)] == pytest.approx(gold[date(2019, 12, 18)], rel=1e-4)
    assert values[date(2019, 12, 19)] == pytest.approx(gold[date(2019, 12, 19)], rel=1e-4)


def test_an_unexplained_jump_stops_the_build_and_so_do_bad_inputs(tmp_path):
    folder, store, _ = write_inputs(tmp_path, jump=date(2023, 3, 1))
    with pytest.raises(ms.MixSnapshotError, match="unexplained move"):
        ms.prepare(folder, store, tmp_path / "snap")
    (folder / "notes.csv").write_text("x")
    with pytest.raises(ms.MixSnapshotError, match="unexpected file name"):
        ms.prepare(folder, store, tmp_path / "snap2")
    with pytest.raises(ms.MixSnapshotError, match="no GOLDBEES rows"):
        ms.prepare(tmp_path / "empty", store, tmp_path / "snap3")


def test_the_cli_builds_the_snapshot(tmp_path, capsys):
    folder, store, _ = write_inputs(tmp_path)
    args = ["--registry", str(tmp_path / "r.sqlite"), "prepare-mix-snapshot", "--gold", str(folder)]
    assert main([*args, "--index-store", str(store), "--out", str(tmp_path / "snap")]) == 0
    assert "splits_applied" in capsys.readouterr().out


def hand_prices(nifty, gold, start=date(2021, 1, 27)):
    days = list(weekdays(start, start + timedelta(days=30)))[: len(nifty)]
    return sm.Prices(days, {"nifty": nifty, "gold": gold})


def test_the_rebalance_trades_the_day_after_month_end_and_weights_drift():
    prices = hand_prices([100, 100, 100, 100, 110, 110], [100] * 6)
    plan = sm.schedule(prices, "S")
    assert min(plan) == 3  # month end is index 2 (29 January), traded the next day
    sim = sm.simulate(prices, plan)
    assert sim.weights[2] == {"nifty": 0.0, "gold": 0.0}
    assert sim.weights[3]["nifty"] == pytest.approx(0.5)
    assert sim.weights[4]["nifty"] > 0.5 > sim.weights[4]["gold"]  # drift after Nifty rose


def test_costs_of_the_first_purchase_known_answer():
    prices = hand_prices([100] * 5, [100] * 5)
    sim = sm.simulate(prices, {1: {"nifty": 0.5, "gold": 0.5}})
    cash = (1 + sm.CASH_ANNUAL) ** (1 / fr.YEAR) - 1
    total = 1 + cash
    cost = 2 * (0.5 * total * (fr.STT + fr.SLIPPAGE + fr.STAMP_BUY) + sm.BROKERAGE_FRACTION)
    assert sim.returns[1] == pytest.approx((total - cost) - 1)
    assert sim.turnover[1] == pytest.approx(1.0)
    higher = sm.simulate(prices, {1: {"nifty": 0.5, "gold": 0.5}}, fr.STRESS_SLIPPAGE)
    assert higher.returns[1] < sim.returns[1]


def test_arm_f_holds_a_half_only_above_its_average():
    n = 260
    days = list(weekdays(date(2021, 1, 1), date(2022, 3, 1)))[:n]
    prices = sm.Prices(
        days, {"nifty": [100 + i for i in range(n)], "gold": [500 - i for i in range(n)]}
    )
    assert sm.targets(prices, 150, "F") is None
    assert sm.targets(prices, 250, "F") == {"nifty": 0.5, "gold": 0.0}
    assert sm.targets(prices, 10, "S") == {"nifty": 0.5, "gold": 0.5}


def test_run_both_arms_end_to_end(tmp_path):
    snap = snapshot(tmp_path, gold_drift=0.0006)
    for arm in sm.ARMS:
        m = get_experiment("static_mix")({"arm": arm}, 20, snap).metrics
        assert m["costs_are_assumed"] is True and m["develop.turnover_percent"] > 0
        assert "develop.dsr_at_2_trials" in m and "stress.shifted_rebalance_keeps_sign" in m
        keys = [
            k
            for k, v in m.items()
            if isinstance(v, bool) and k.startswith(("develop.", "validate.", "stress."))
        ]
        assert m["passes_all_failure_conditions"] == all(m[k] for k in keys)
    s = get_experiment("static_mix")({"arm": "S"}, 20, snap).metrics
    assert s["develop.mix.max_drawdown_percent"] < s["develop.benchmark.max_drawdown_percent"]
    assert 40 < s["develop.average_weight_percent.nifty"] < 60


def test_preflight_params_holdout_and_shipped_configs(tmp_path):
    from svetrix_lab.formats import load_experiment_config, load_hypothesis

    snap = snapshot(tmp_path)
    assert sm.preflight({"arm": "S"}, 1, snap) == []
    assert any("arm" in p for p in sm.preflight({"arm": "X"}, 1, snap))
    assert any("unknown" in p for p in sm.preflight({"arm": "S", "w": 1}, 1, snap))
    assert any("cannot read" in p for p in sm.preflight({"arm": "S"}, 1, tmp_path / "no"))
    (snap / "SNAPSHOT.json").write_text(json.dumps({"cut_off": "2026-03-01"}))
    assert any("hold-out" in p for p in sm.preflight({"arm": "S"}, 1, snap))
    root = Path(__file__).resolve().parent.parent
    assert load_hypothesis(root / "hypotheses" / "H-020.yaml").id == "H-020"
    arms = []
    for name in ("E-020-a", "E-020-b"):
        cfg = load_experiment_config(root / "experiments" / f"{name}.yaml")
        assert cfg.hypothesis_id == "H-020" and cfg.experiment == "static_mix"
        arms.append(sm._check_params(cfg.params)["arm"])
    assert arms == ["S", "F"]
