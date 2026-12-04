import math
from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest

from svetrix_lab import expiry_day as ed
from svetrix_lab import overnight_intraday as oi
from svetrix_lab import weekly_condor as wc
from svetrix_lab.experiments import get_experiment

from .test_weekly_condor import spread_table, stub_cost, write_static

STUB_FEE = 2000
FORWARD = 25000
SHIFT = 6.0  # added to the two at-the-money options at the 15:20 and 15:21 bars


@pytest.fixture(autouse=True)
def _stub_costs(monkeypatch):
    monkeypatch.setattr(wc, "default_cost_fn", lambda: stub_cost)


def write_sessions(root, expiry, sessions, *, shift=SHIFT, drop_bars=()):
    """One expiry folder with a file per session holding the 03:50, 03:51, 09:50 and 09:51 bars.

    Prices are the same on every bar except the two at-the-money options, which cost ``shift``
    more at the evening bars. So a seller who sells in the evening and buys back next morning keeps
    2 x shift a unit, and one who sells in the morning and buys back that evening loses it.
    """
    folder = root / "candles" / "underlying=NIFTY" / f"expiry={expiry}"
    folder.mkdir(parents=True, exist_ok=True)
    for day in sessions:
        rows = []
        for strike in range(FORWARD - 1500, FORWARD + 1501, 50):
            for kind in ("CE", "PE"):
                intrinsic = max(FORWARD - strike, 0) if kind == "CE" else max(strike - FORWARD, 0)
                base = round(intrinsic + 120 * math.exp(-(((strike - FORWARD) / 150) ** 2)), 2)
                for hour, minute in ((3, 50), (3, 51), (9, 50), (9, 51)):
                    if (day, hour, minute) in drop_bars:
                        continue
                    price = base + (shift if hour == 9 and strike == FORWARD else 0.0)
                    ts = datetime(day.year, day.month, day.day, hour, minute, tzinfo=UTC)
                    rows.append(
                        (
                            f"NSE-NIFTY-{strike}-{kind}",
                            float(strike),
                            kind,
                            ts,
                            price,
                            price,
                            price,
                            price,
                            100,
                        )
                    )
        pl.DataFrame(
            rows,
            schema=[
                "symbol",
                "strike",
                "option_type",
                "ts",
                "open",
                "high",
                "low",
                "close",
                "volume",
            ],
            orient="row",
        ).write_parquet(folder / f"trade_date={day}.parquet")


def sessions_of(expiry):
    """Friday, Monday, Tuesday, Wednesday and the Thursday expiry day."""
    return [expiry - timedelta(days=6), *(expiry - timedelta(days=k) for k in (3, 2, 1)), expiry][
        :5
    ]


def make_snapshot(root, **kw):
    expiry, thursdays = date(2021, 1, 7), []
    while expiry <= ed.THURSDAY_LAST:
        thursdays.append(expiry)
        expiry += timedelta(days=7)
    for e in [*thursdays, date(2025, 9, 2)]:
        days = (
            sessions_of(e) if e.weekday() == 3 else [e - timedelta(days=k) for k in (4, 3, 2, 1, 0)]
        )
        write_sessions(root, e, days, **kw)
    write_static(root, {date(2021, 1, 7): 1.0})
    return root


HAND = {
    (25000.0, "CE"): 100.0,
    (25000.0, "PE"): 100.0,
    (25100.0, "CE"): 50.0,
    (24900.0, "PE"): 48.0,
}


def test_round_trip_known_answer_and_eight_fills_dated_on_each_order():
    sel, _ = ed.select_structure(HAND, HAND, "S")
    exits = {
        (25000.0, "CE"): 90.0,
        (25000.0, "PE"): 94.0,
        (25100.0, "CE"): 52.0,
        (24900.0, "PE"): 47.0,
    }
    seen = []

    def cost(day, side, turnover):
        seen.append((day, side))
        return wc.Fee(STUB_FEE, False, ("stub",))

    trip, why = oi.price_round_trip(
        sel, exits, date(2024, 1, 2), date(2024, 1, 3), spread_table(), cost
    )
    assert why is None
    # Per unit: short call 100-90, short put 100-94, long call 52-50, long put 47-48 = 10+6+2-1.
    assert trip.gross_paise == 17 * 100 * wc.UNITS
    fills = trip.record["fills"]
    assert len(fills) == 8 and all(f["fee_paise"] == STUB_FEE for f in fills)
    assert [(d.isoformat(), s) for d, s in seen] == [
        ("2024-01-02", "sell"),
        ("2024-01-03", "buy"),
        ("2024-01-02", "sell"),
        ("2024-01-03", "buy"),
        ("2024-01-02", "buy"),
        ("2024-01-03", "sell"),
        ("2024-01-02", "buy"),
        ("2024-01-03", "sell"),
    ]
    assert (
        fills[0]["value_paise"] == 100 * 100 * wc.UNITS
        and fills[1]["value_paise"] == 90 * 100 * wc.UNITS
    )


def test_round_trip_skips_a_missing_or_zero_exit_price():
    sel, _ = ed.select_structure(HAND, HAND, "S")
    exits = {(25000.0, "CE"): 90.0, (25000.0, "PE"): 94.0, (25100.0, "CE"): 52.0}
    assert (
        oi.price_round_trip(
            sel, exits, date(2024, 1, 2), date(2024, 1, 3), spread_table(), stub_cost
        )[1]
        == "missing_exit_leg"
    )
    exits[(24900.0, "PE")] = 0.0
    assert (
        oi.price_round_trip(
            sel, exits, date(2024, 1, 2), date(2024, 1, 3), spread_table(), stub_cost
        )[1]
        == "bad_exit_price"
    )


def test_the_overnight_arm_sells_dear_in_the_evening_and_the_day_arm_loses_the_same(tmp_path):
    snap = make_snapshot(tmp_path)
    over, skips_o = oi.build_trades(snap, "O", stub_cost)
    day, skips_d = oi.build_trades(snap, "D", stub_cost)
    assert over["develop"] and len(over["develop"]) == len(day["develop"])
    assert {t.gross_paise for t in over["develop"]} == {int(2 * SHIFT * 100) * wc.UNITS}
    assert {t.gross_paise for t in day["develop"]} == {-int(2 * SHIFT * 100) * wc.UNITS}
    assert len(over["tuesday"]) == 4 and len(day["tuesday"]) == 4
    assert not skips_o and not skips_d


def test_four_entry_sessions_per_expiry_and_the_expiry_day_is_never_one(tmp_path):
    snap = make_snapshot(tmp_path)
    over, _ = oi.build_trades(snap, "O", stub_cost)
    expiries = {date(2021, 1, 7)}
    first = [t for t in over["develop"] if t.entry < date(2021, 1, 8)]
    assert [t.entry for t in first] == [
        date(2021, 1, 1),
        date(2021, 1, 4),
        date(2021, 1, 5),
        date(2021, 1, 6),
    ]
    assert all(t.entry not in expiries for t in first)
    assert [t.exit for t in first] == [
        date(2021, 1, 4),
        date(2021, 1, 5),
        date(2021, 1, 6),
        date(2021, 1, 7),
    ]
    assert [oi.is_long_night(t) for t in first] == [True, False, False, False]  # Friday to Monday


def test_day_arm_enters_and_exits_on_the_same_session(tmp_path):
    day, _ = oi.build_trades(make_snapshot(tmp_path), "D", stub_cost)
    assert all(t.entry == t.exit for t in day["develop"])


def test_counted_skips_for_missing_bars_files_and_the_expiry_day(tmp_path):
    snap = make_snapshot(tmp_path, drop_bars={(date(2021, 1, 5), 9, 51)})
    over, skips = oi.build_trades(snap, "O", stub_cost)
    assert skips["develop.no_listed_strike"] == 1  # the 2021-01-05 evening fill bar is missing
    (
        snap
        / "candles"
        / "underlying=NIFTY"
        / "expiry=2021-01-14"
        / "trade_date=2021-01-14.parquet"
    ).unlink()
    _, skips = oi.build_trades(snap, "O", stub_cost)
    assert skips["develop.no_expiry_day_file"] == 1
    (
        snap
        / "candles"
        / "underlying=NIFTY"
        / "expiry=2021-01-21"
        / "trade_date=2021-01-18.parquet"
    ).write_bytes(b"bad")
    _, skips = oi.build_trades(snap, "O", stub_cost)
    assert skips["develop.unreadable_file"] >= 1


def test_run_end_to_end_overnight_passes_and_the_day_arm_fails(tmp_path):
    snap = make_snapshot(tmp_path)
    over = get_experiment("overnight_intraday_butterfly")(
        {"arm": "O", "n_boot": 200}, 1, snap
    ).metrics
    dayr = get_experiment("overnight_intraday_butterfly")(
        {"arm": "D", "n_boot": 200}, 1, snap
    ).metrics
    assert over["develop.n"] >= oi.MIN_SAMPLE and over["develop.enough_sample"] is True
    assert (
        over["develop.positive_gate_years"] == 4 and over["passes_all_failure_conditions"] is True
    )
    assert dayr["passes_all_failure_conditions"] is False
    assert over["costs_verified"] is False and over["spread_is_assumed"] is True
    assert (
        over["develop.gross_overnight_minus_intraday_mean_rupees"]
        == dayr["develop.gross_overnight_minus_intraday_mean_rupees"]
    )
    assert over["develop.gross_overnight_minus_intraday_mean_rupees"] == 2 * 2 * SHIFT * wc.UNITS
    assert over["develop.long_night.n"] > 0 and over["tuesday_regime.n"] == 4
    assert "year.2021.mean_rupees" in over


def test_a_thin_sample_is_a_failed_verdict_not_an_error(tmp_path):
    snap = make_snapshot(tmp_path)
    for folder in (snap / "candles" / "underlying=NIFTY").glob("expiry=202[2-5]*"):
        for f in folder.glob("*.parquet"):
            f.unlink()
    result = get_experiment("overnight_intraday_butterfly")({"arm": "O", "n_boot": 50}, 1, snap)
    assert result.metrics["develop.enough_sample"] is False
    assert result.metrics["passes_all_failure_conditions"] is False


def test_params_and_preflight(tmp_path, monkeypatch):
    snap = make_snapshot(tmp_path)
    assert oi.preflight({"arm": "O"}, 1, snap) == []
    assert any("arm" in p for p in oi.preflight({"arm": "X"}, 1, snap))
    assert any("unknown" in p for p in oi.preflight({"arm": "O", "wing": 50}, 1, snap))
    assert any("n_boot" in p for p in oi.preflight({"arm": "O", "n_boot": 0}, 1, snap))
    assert any("missing" in p for p in oi.preflight({"arm": "O"}, 1, tmp_path / "nowhere"))

    def fee(on, side, turnover):
        if on < date(2023, 4, 1):
            raise oi.SvetrixError(f"no stt rate for {on}")
        return wc.Fee(STUB_FEE, False, ())

    monkeypatch.setattr(wc, "default_cost_fn", lambda: fee)
    problems = oi.preflight({"arm": "O"}, 1, snap)
    assert (
        len(problems) == 1 and "first 2021-01-01" in problems[0]
    )  # a session date, not only expiries
    monkeypatch.setattr(wc, "default_cost_fn", lambda: stub_cost)
    (snap / "SNAPSHOT.json").write_text('{"cut_off": "2026-03-01"}')
    assert any("hold-out" in p for p in oi.preflight({"arm": "O"}, 1, snap))


def test_the_shipped_configs_match_the_registered_hypothesis_and_arms():
    from pathlib import Path

    from svetrix_lab.formats import load_experiment_config, load_hypothesis

    root = Path(__file__).resolve().parent.parent
    hyp = load_hypothesis(root / "hypotheses" / "H-002.yaml")
    arms = []
    for name in ("E-002-a", "E-002-b"):
        cfg = load_experiment_config(root / "experiments" / f"{name}.yaml")
        assert cfg.hypothesis_id == hyp.id == "H-002"
        assert cfg.experiment == "overnight_intraday_butterfly"
        arms.append(oi._check_params(cfg.params)["arm"])
    assert arms == ["O", "D"]


def overlapping_snapshot(tmp_path):
    """The 2021-01-14 window starts on two sessions the 2021-01-07 window already has."""
    snap = make_snapshot(tmp_path)
    folder = snap / "candles" / "underlying=NIFTY" / "expiry=2021-01-14"
    for f in folder.glob("*.parquet"):
        f.unlink()
    write_sessions(
        snap,
        date(2021, 1, 14),
        [
            date(2021, 1, 6),
            date(2021, 1, 7),
            date(2021, 1, 11),
            date(2021, 1, 12),
            date(2021, 1, 14),
        ],
    )
    return snap


@pytest.mark.parametrize("arm", ["O", "D"])
def test_a_day_in_two_windows_is_traded_once_on_the_nearest_expiry(tmp_path, arm):
    snap = overlapping_snapshot(tmp_path)
    trades, skips = oi.build_trades(snap, arm, stub_cost)
    days = [t.entry for t in trades["develop"]]
    assert len(days) == len(set(days))
    assert (
        skips["develop.day_taken_by_nearer_expiry"] == 1
    )  # 2021-01-06; 2021-01-07 is the first expiry day
    first_window = [t for t in trades["develop"] if date(2021, 1, 6) == t.entry]
    assert len(first_window) == 1
    nearest = sessions_of(date(2021, 1, 7))
    if arm == "O":
        assert first_window[0].exit == nearest[-1]  # the 2021-01-07 window, not the later one
    result = get_experiment("overnight_intraday_butterfly")({"arm": arm, "n_boot": 50}, 1, snap)
    assert result.metrics["develop.n"] > 0


def test_preflight_runs_the_harness_record_check_and_reports_a_duplicate_day(tmp_path, monkeypatch):
    snap = overlapping_snapshot(tmp_path)
    assert oi.preflight({"arm": "O"}, 1, snap) == []
    original = oi.build_trades

    def duplicated(snapshot, arm, cost):
        trades, skips = original(snapshot, arm, cost)
        trades["develop"].append(trades["develop"][0])
        return trades, skips

    monkeypatch.setattr(oi, "build_trades", duplicated)
    problems = oi.preflight({"arm": "O"}, 1, snap)
    assert len(problems) == 1 and "develop records are not valid" in problems[0]
