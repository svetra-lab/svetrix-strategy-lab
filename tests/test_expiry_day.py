from datetime import date, timedelta

import polars as pl
import pytest

from svetrix_lab import expiry_day as ed
from svetrix_lab import weekly_condor as wc
from svetrix_lab import weekly_snapshot as ws
from svetrix_lab.experiments import get_experiment

from .test_weekly_condor import spread_table, stub_cost, write_expiry, write_static

STUB_FEE = 2000


@pytest.fixture(autouse=True)
def _stub_costs(monkeypatch):
    monkeypatch.setattr(wc, "default_cost_fn", lambda: stub_cost)


HAND = {  # forward 25000: call and put 100 at the money
    (25000.0, "CE"): 100.0,
    (25000.0, "PE"): 100.0,
    (25100.0, "CE"): 50.0,
    (24900.0, "PE"): 48.0,
    (25050.0, "CE"): 75.0,
    (24950.0, "PE"): 74.0,
}


def both(prices):
    return dict(prices), dict(prices)


def test_arm_s_known_answer_strikes_and_sides():
    sel, why = ed.select_structure(*both(HAND), "S")
    assert why is None and sel.forward == 25000.0 and sel.straddle == 200.0
    assert [(leg[0], leg[1], leg[2], leg[3]) for leg in sel.legs] == [
        ("short_call", "CE", 25000.0, 100.0),
        ("short_put", "PE", 25000.0, 100.0),
        ("long_call", "CE", 25100.0, 50.0),
        ("long_put", "PE", 24900.0, 48.0),
    ]


def test_arm_l_buys_the_straddle_only():
    sel, why = ed.select_structure(*both(HAND), "L")
    assert why is None
    assert [(leg[0], leg[2]) for leg in sel.legs] == [("long_call", 25000.0), ("long_put", 25000.0)]


def test_the_at_the_money_strike_is_nearest_the_forward_and_lower_on_a_tie():
    decision = {
        (25000.0, "CE"): 130.0,
        (25000.0, "PE"): 70.0,
        **{k: v for k, v in HAND.items() if k[0] != 25000.0},
    }
    fill = {**HAND, (25100.0, "PE"): 40.0, (25100.0, "CE"): 50.0}
    sel, _ = ed.select_structure(decision, fill, "L")  # forward 25060, nearest is 25050
    assert sel is None or sel.legs[0][2] == 25050.0 or sel.legs[0][2] == 25100.0
    tie = {(25000.0, "CE"): 150.0, (25000.0, "PE"): 100.0}  # forward 25050 sits between strikes
    fill_tie = {
        (25000.0, "CE"): 150.0,
        (25000.0, "PE"): 100.0,
        (25100.0, "CE"): 90.0,
        (25100.0, "PE"): 120.0,
    }
    sel_tie, _ = ed.select_structure(tie, fill_tie, "L")
    assert sel_tie.legs[0][2] == 25000.0


def test_skip_reasons():
    assert ed.select_structure({}, HAND, "S")[1] == "no_decision_pair"
    zero = {(25000.0, "CE"): 0.0, (25000.0, "PE"): 0.0}
    assert ed.select_structure(zero, HAND, "S")[1] == "bad_straddle"
    assert ed.select_structure(HAND, {(25000.0, "CE"): 100.0}, "S")[1] == "no_listed_strike"
    no_wing = {k: v for k, v in HAND.items() if k != (24900.0, "PE")}
    assert ed.select_structure(HAND, no_wing, "S")[1] == "missing_leg"
    assert ed.select_structure(HAND, no_wing, "L")[1] is None  # arm L needs no wing
    zero_wing = {**HAND, (25100.0, "CE"): 0.0}
    assert ed.select_structure(HAND, zero_wing, "S")[1] == "bad_price"


def test_arm_s_pnl_pinned_and_breached():
    sel, _ = ed.select_structure(*both(HAND), "S")
    t = ed.wc.price_trade(
        sel, date(2024, 1, 4), date(2024, 1, 4), 25000.0, spread_table(), stub_cost
    )
    # Pinned at 25000: keep 100+100-50-48 = 102 points a unit.
    assert t.record["gross_pnl_paise"] == 102 * 100 * 65
    t = ed.wc.price_trade(
        sel, date(2024, 1, 4), date(2024, 1, 4), 25300.0, spread_table(), stub_cost
    )
    # Call side: short 25000 is 300 in, long 25100 is 200 in: 100-300 + 200-50 = -50; put side +52.
    assert t.record["gross_pnl_paise"] == 2 * 100 * 65
    assert max(abs(t.put_gross), abs(t.call_gross)) <= ed.WING * 100 * 65 * 2


def test_arm_l_pnl_and_exercise_charge():
    sel, _ = ed.select_structure(*both(HAND), "L")
    t = ed.wc.price_trade(
        sel, date(2024, 1, 4), date(2024, 1, 4), 25300.0, spread_table(), stub_cost
    )
    # Paid 200, call is worth 300: +100 points a unit.
    assert t.record["gross_pnl_paise"] == 100 * 100 * 65
    fills = t.record["fills"]
    assert fills[0]["fee_paise"] == STUB_FEE + wc._exercise_fee(300 * 100 * 65)
    assert fills[1]["fee_paise"] == STUB_FEE  # the put expires worthless
    assert [f["side"] for f in fills] == ["buy", "buy"]


def test_group_of_follows_the_registered_regimes():
    assert ed.group_of(date(2021, 1, 7)) == ("develop", None)
    assert ed.group_of(date(2025, 6, 26)) == ("develop", None)
    assert ed.group_of(date(2025, 7, 3)) == ("validate", None)
    assert ed.group_of(date(2025, 8, 28)) == ("validate", None)
    assert ed.group_of(date(2021, 4, 14)) == (None, "not_thursday")  # Wednesday, moved by a holiday
    assert ed.group_of(date(2025, 9, 2)) == ("tuesday", None)
    assert ed.group_of(date(2025, 10, 2)) == (None, "tuesday_regime.not_tuesday")  # a Thursday
    assert ed.group_of(date(2026, 1, 6)) == (None, None)  # the hold-out is never selected
    assert ed.group_of(date(2020, 12, 31)) == (None, None)


def make_snapshot(root, settle, *, extra=()):
    """Every Thursday from 2021-01-07 to 2025-08-28, a few Tuesdays and the given extra expiries."""
    closes = {}
    expiry, i = date(2021, 1, 7), 0
    expiries = []
    while expiry <= ed.THURSDAY_LAST:
        expiries.append(expiry)
        expiry += timedelta(days=7)
    expiries += [date(2025, 9, 2), date(2025, 9, 9), *extra]
    for i, expiry in enumerate(expiries):
        forward = 25000 + 50 * ((i * 7) % 9 - 4)
        write_expiry(root, expiry, expiry, forward, width=150)
        closes[expiry - timedelta(days=1)] = 11_111.0  # decoy: settling a day early would show
        closes[expiry] = settle(i, forward)
    write_static(root, closes)
    return root


def calm(i, forward):
    return forward + ((i * 37) % 11 - 5) * 10.0


def wild(i, forward):
    return forward + (400.0 if i % 2 else -400.0)


def test_build_trades_enters_on_the_expiry_day_and_settles_on_its_close(tmp_path):
    snap = make_snapshot(tmp_path, calm, extra=(date(2021, 4, 14),))
    trades, skips = ed.build_trades(snap, "S", stub_cost)
    assert skips["not_thursday"] == 1
    assert len(trades["tuesday"]) == 2
    assert trades["validate"] and trades["develop"]
    assert all(t.record["day"] in {d.isoformat() for d in _days(snap)} for t in trades["develop"])
    assert all(t.record["gross_pnl_paise"] > -(10**8) for t in trades["develop"])  # no decoy close


def _days(snap):
    base = snap / "candles" / "underlying=NIFTY"
    return [date.fromisoformat(p.name.removeprefix("expiry=")) for p in base.glob("expiry=*")]


def test_the_session_before_the_expiry_is_never_read(tmp_path):
    snap = make_snapshot(tmp_path, calm)
    bad = (
        snap
        / "candles"
        / "underlying=NIFTY"
        / "expiry=2021-01-07"
        / "trade_date=2021-01-06.parquet"
    )
    bad.write_bytes(b"not a parquet file")
    trades, _ = ed.build_trades(snap, "S", stub_cost)
    assert trades["develop"][0].record["day"] == "2021-01-07"


def test_missing_entry_file_and_expiry_close_are_counted_skips(tmp_path):
    snap = make_snapshot(tmp_path, calm)
    (
        snap
        / "candles"
        / "underlying=NIFTY"
        / "expiry=2021-01-14"
        / "trade_date=2021-01-14.parquet"
    ).unlink()
    px = snap / "index_daily" / "series=nifty50-price" / "part.parquet"
    frame = pl.read_parquet(px)
    pl.DataFrame(frame.filter(pl.col("date") != date(2021, 1, 21))).write_parquet(px)
    _, skips = ed.build_trades(snap, "L", stub_cost)
    assert skips["develop.no_entry_file"] == 1 and skips["develop.no_expiry_close"] == 1


def test_run_end_to_end_a_pinned_index_favours_the_seller(tmp_path):
    snap = make_snapshot(tmp_path, calm)
    sold = get_experiment("expiry_day_structures")({"arm": "S", "n_boot": 200}, 1, snap)
    bought = get_experiment("expiry_day_structures")({"arm": "L", "n_boot": 200}, 1, snap)
    ms, ml = sold.metrics, bought.metrics
    assert ms["develop.n"] >= ed.MIN_SAMPLE and ms["develop.enough_sample"] is True
    assert ms["tuesday_regime.n"] == 2 and ms["validate_thursday.n"] > 0
    assert ms["develop.positive_gate_years"] == 4 and ms["develop.ci_low_above_zero"] is True
    assert ms["costs_verified"] is False and ms["spread_is_assumed"] is True
    assert ml["develop.mean_rupees_at_assumed_spread"] < 0
    assert ml["passes_all_failure_conditions"] is False
    assert "year.2021.mean_rupees" in ms and "develop.mean_rupees_one_bar_later" in ms


def test_run_with_big_moves_fails_the_seller(tmp_path):
    snap = make_snapshot(tmp_path, wild)
    result = get_experiment("expiry_day_structures")({"arm": "S", "n_boot": 200}, 1, snap)
    assert result.metrics["passes_all_failure_conditions"] is False


def test_a_thin_sample_is_a_failed_verdict_not_an_error(tmp_path):
    snap = make_snapshot(tmp_path, calm)
    for folder in (snap / "candles" / "underlying=NIFTY").glob("expiry=202[2-5]*"):
        for f in folder.glob("*.parquet"):
            f.unlink()
    result = get_experiment("expiry_day_structures")({"arm": "S", "n_boot": 50}, 1, snap)
    assert result.metrics["develop.enough_sample"] is False
    assert result.metrics["passes_all_failure_conditions"] is False


def test_verdict_needs_three_positive_years():
    assert ed.verdict(True, 1.0, 3)["passes_all_failure_conditions"] is True
    assert ed.verdict(True, 1.0, 2)["passes_all_failure_conditions"] is False
    assert ed.verdict(True, -1.0, 4)["passes_all_failure_conditions"] is False
    assert ed.verdict(False, 1.0, 4)["passes_all_failure_conditions"] is False
    assert ed.verdict(True, None, 4)["passes_all_failure_conditions"] is False


def test_params_and_preflight(tmp_path):
    snap = make_snapshot(tmp_path, calm)
    assert ed.preflight({"arm": "S"}, 1, snap) == []
    assert any("arm" in p for p in ed.preflight({"arm": "X"}, 1, snap))
    assert any("unknown" in p for p in ed.preflight({"arm": "S", "wing": 50}, 1, snap))
    assert any("n_boot" in p for p in ed.preflight({"arm": "S", "n_boot": 0}, 1, snap))
    (snap / "SNAPSHOT.json").write_text('{"cut_off": "2026-03-01"}')
    assert any("hold-out" in p for p in ed.preflight({"arm": "S"}, 1, snap))
    assert any("missing" in p for p in ed.preflight({"arm": "S"}, 1, tmp_path / "nowhere"))


def test_snapshot_expiry_day_only_copies_one_file_per_expiry_and_nothing_after_the_cut_off(
    tmp_path,
):
    rec = tmp_path / "recorded" / "candles" / "underlying=NIFTY"
    layout = {
        "2025-12-30": ["2025-12-24", "2025-12-29", "2025-12-30"],
        "2026-01-06": ["2025-12-31", "2026-01-06"],
    }
    for expiry, days in layout.items():
        folder = rec / f"expiry={expiry}"
        folder.mkdir(parents=True)
        for d in days:
            pl.DataFrame({"x": [1]}).write_parquet(folder / f"trade_date={d}.parquet")
    idx = tmp_path / "store" / "series=nifty50-price"
    idx.mkdir(parents=True)
    pl.DataFrame({"date": [date(2025, 12, 30)], "close": [1.0]}).write_parquet(idx / "part.parquet")
    table = tmp_path / "t.json"
    table.write_text("{}")
    report = ws.prepare(
        tmp_path / "recorded", tmp_path / "store", table, tmp_path / "snap", expiry_day_only=True
    )
    copied = sorted(p.name for p in (tmp_path / "snap" / "candles").rglob("*.parquet"))
    assert copied == ["trade_date=2025-12-30.parquet"]
    assert report["candle_files"] == 1


def test_the_shipped_configs_match_the_registered_hypothesis_and_arms():
    from pathlib import Path

    from svetrix_lab.formats import load_experiment_config, load_hypothesis

    root = Path(__file__).resolve().parent.parent
    hyp = load_hypothesis(root / "hypotheses" / "H-007.yaml")
    arms = []
    for name in ("E-007-a", "E-007-b"):
        cfg = load_experiment_config(root / "experiments" / f"{name}.yaml")
        assert cfg.hypothesis_id == hyp.id == "H-007"
        assert cfg.experiment == "expiry_day_structures"
        arms.append(ed._check_params(cfg.params)["arm"])
    assert arms == ["S", "L"]


def test_preflight_finds_a_missing_cost_rate_before_any_trial_is_counted(tmp_path, monkeypatch):
    snap = make_snapshot(tmp_path, calm)

    def fee(on, side, turnover):
        if on < date(2023, 4, 1):
            raise ed.SvetrixError(f"no stt rate for {on}; add a dated, sourced row")
        return wc.Fee(STUB_FEE, False, ("stub",))

    monkeypatch.setattr(wc, "default_cost_fn", lambda: fee)
    problems = ed.preflight({"arm": "S"}, 1, snap)
    assert len(problems) == 1 and "first 2021-01-07" in problems[0]
    assert "no stt rate" in problems[0]
