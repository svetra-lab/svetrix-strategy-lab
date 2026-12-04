import json
import math
import subprocess
from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest

from svetrix_lab import weekly_condor as wc
from svetrix_lab.cli import main
from svetrix_lab.experiments import get_experiment

STUB_FEE = 2000  # paise per order, so Rs 20


def stub_cost(on, side, turnover):
    return wc.Fee(STUB_FEE, False, ("stub rate rows",))


@pytest.fixture(autouse=True)
def _stub_costs(monkeypatch):
    monkeypatch.setattr(wc, "default_cost_fn", lambda: stub_cost)


def spread_table(half=0.10):
    edges = (0.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0)
    bands = [
        {
            "low": lo,
            "high": edges[k + 1] if k + 1 < len(edges) else None,
            "n": 100,
            "median_half_spread": half,
            "p75_half_spread": half,
        }
        for k, lo in enumerate(edges)
    ]
    return {
        "version": 1,
        "unit": "points",
        "label": "test",
        "min_obs": 30,
        "sessions": ["2026-11-30"],
        "n_quotes": 800,
        "bands": bands,
    }


def write_expiry(
    root, expiry, entry, forward, *, drop=(), fill_shift=0.0, late_shift=0.0, width=500
):
    """One expiry folder with an entry-day file holding the 03:50, 03:51 and 03:52 bars."""
    rows = []
    for strike in range(int(forward) - 1500, int(forward) + 1501, 50):
        for kind in ("CE", "PE"):
            if (strike, kind) in drop:
                continue
            intrinsic = max(forward - strike, 0) if kind == "CE" else max(strike - forward, 0)
            tv = 120 * math.exp(-(((strike - forward) / width) ** 2))
            price = round(intrinsic + tv, 2)
            for minute, shift in ((50, 0.0), (51, fill_shift), (52, late_shift)):
                ts = datetime(entry.year, entry.month, entry.day, 3, minute, tzinfo=UTC)
                p = round(price + shift, 2)
                rows.append(
                    (f"NSE-NIFTY-{strike}-{kind}", float(strike), kind, ts, p, p, p, p, 100)
                )
    df = pl.DataFrame(
        rows,
        schema=["symbol", "strike", "option_type", "ts", "open", "high", "low", "close", "volume"],
        orient="row",
    )
    folder = root / "candles" / "underlying=NIFTY" / f"expiry={expiry}"
    folder.mkdir(parents=True, exist_ok=True)
    df.write_parquet(folder / f"trade_date={entry}.parquet")


def write_static(root, closes):
    px = root / "index_daily" / "series=nifty50-price"
    px.mkdir(parents=True, exist_ok=True)
    days = sorted(closes)
    pl.DataFrame({"date": days, "close": [closes[d] for d in days]}).write_parquet(
        px / "part.parquet"
    )
    (root / "spread_table.json").write_text(json.dumps(spread_table()))
    (root / "SNAPSHOT.json").write_text(json.dumps({"cut_off": "2025-12-31"}))


def make_snapshot(root, n_weeks, settle, *, start=date(2024, 1, 4)):
    """Weekly expiries from ``start``. ``settle(i, forward)`` gives the expiry-day index close."""
    closes = {}
    for i in range(n_weeks):
        expiry = start + timedelta(days=7 * i)
        entry = expiry - timedelta(days=6)
        forward = 25000 + 50 * ((i * 7) % 9 - 4)
        write_expiry(root, expiry, entry, forward)
        closes[entry] = 11_111.0  # a decoy: settling on the wrong day would show as a huge loss
        closes[expiry] = settle(i, forward)
    write_static(root, closes)
    return root


def decision_and_fill(prices):
    return ({(k, t): v for (k, t), v in prices.items()},) * 2


HAND = {  # forward 25000: call and put 100 at the money, so S = 200 and the reach is 250
    (25000.0, "CE"): 100.0,
    (25000.0, "PE"): 100.0,
    (24750.0, "PE"): 30.0,
    (24700.0, "PE"): 22.0,
    (25250.0, "CE"): 28.0,
    (25300.0, "CE"): 20.0,
    (24800.0, "PE"): 40.0,
    (25200.0, "CE"): 38.0,
    (24650.0, "PE"): 15.0,
    (25350.0, "CE"): 14.0,
}


def test_select_known_answer():
    dec, fill = decision_and_fill(HAND)
    sel, why = wc.select_condor(dec, fill, 50)
    assert why is None and sel.forward == 25000.0 and sel.straddle == 200.0
    assert [(lg[0], lg[2]) for lg in sel.legs] == [
        ("short_put", 24750.0),
        ("long_put", 24700.0),
        ("short_call", 25250.0),
        ("long_call", 25300.0),
    ]
    sel100, _ = wc.select_condor(dec, fill, 100)
    assert sel100 is None or [lg[2] for lg in sel100.legs][1] == 24650.0


def test_select_skip_reasons():
    dec, fill = decision_and_fill(HAND)
    assert wc.select_condor({}, fill, 50)[1] == "no_decision_pair"
    assert (
        wc.select_condor({(25000.0, "CE"): 0.0, (25000.0, "PE"): 0.0}, fill, 50)[1]
        == "bad_straddle"
    )
    no_put = {k: v for k, v in HAND.items() if not (k[1] == "PE" and k[0] <= 24750)}
    assert wc.select_condor(dec, no_put, 50)[1] == "no_short_strike"
    no_long = {k: v for k, v in HAND.items() if k != (24700.0, "PE")}
    assert wc.select_condor(dec, no_long, 50)[1] == "missing_leg"
    zero = {**HAND, (25300.0, "CE"): 0.0}
    assert wc.select_condor(dec, zero, 50)[1] == "bad_price"


def test_the_strikes_use_the_fill_bar_listing_and_the_decision_bar_prices():
    dec, fill = decision_and_fill(HAND)
    fill = {**fill, (24750.0, "PE"): 31.0}
    sel, _ = wc.select_condor(dec, fill, 50)
    assert dict((lg[0], lg[3]) for lg in sel.legs)["short_put"] == 31.0


def table():
    return spread_table()


def test_known_answer_pnl_inside_the_wings():
    sel, _ = wc.select_condor(*decision_and_fill(HAND), 50)
    t = wc.price_trade(sel, date(2024, 1, 1), date(2024, 1, 4), 25000.0, table(), stub_cost)
    # Per unit (30-22)+(28-20) = 16 points, times 65 units, in paise.
    assert t.record["gross_pnl_paise"] == 16 * 100 * 65 == 104_000
    assert t.put_gross + t.call_gross == t.record["gross_pnl_paise"]
    fills = t.record["fills"]
    assert [f["side"] for f in fills] == ["sell", "buy", "sell", "buy"]
    assert all(f["half_spread_paise"] == round(0.10 * 100 * 65) == 650 for f in fills)
    assert all(
        f["fee_paise"] == STUB_FEE for f in fills
    )  # nothing in the money, no exercise charge
    assert fills[0]["value_paise"] == 30 * 100 * 65
    net = t.record["gross_pnl_paise"] - 4 * 650 - 4 * STUB_FEE
    assert net == 93_400


def test_known_answer_pnl_with_a_breach_and_an_exercise_charge():
    sel, _ = wc.select_condor(*decision_and_fill(HAND), 50)
    t = wc.price_trade(sel, date(2024, 1, 1), date(2024, 1, 4), 24600.0, table(), stub_cost)
    # Put side: short 24750 is 150 in the money, long 24700 is 100 in the money.
    # Per unit: (30-150) + (100-22) = -42. Call side: +8. Total -34 points.
    assert t.put_gross == -42 * 100 * 65 and t.call_gross == 8 * 100 * 65
    assert t.record["gross_pnl_paise"] == -34 * 100 * 65
    long_put_fee = t.record["fills"][1]["fee_paise"]
    assert long_put_fee == STUB_FEE + wc._exercise_fee(100 * 100 * 65)
    assert wc._exercise_fee(650_000) == 813  # 0.125% of 650,000 is 812.5, rounded half up
    assert t.record["fills"][0]["fee_paise"] == STUB_FEE  # the short leg pays no exercise charge
    assert max(abs(t.put_gross), abs(t.call_gross)) <= 50 * 100 * 65  # loss is capped by the wing


def test_price_helpers():
    assert wc._paise(5.8) == 580 and wc._paise(0.05) == 5 and wc._paise(1234.55) == 123_455
    assert wc.window_of(date(2024, 1, 1), date(2024, 1, 4)) == "develop"
    assert wc.window_of(date(2025, 6, 24), date(2025, 6, 30)) == "develop"
    assert (
        wc.window_of(date(2025, 6, 27), date(2025, 7, 3)) == "purged"
    )  # straddles the develop end
    assert wc.window_of(date(2025, 7, 1), date(2025, 7, 3)) == "validate"
    assert wc.window_of(date(2025, 12, 26), date(2026, 1, 1)) == "purged"
    assert wc.window_of(date(2026, 1, 6), date(2026, 1, 8)) is None


@pytest.mark.parametrize(
    "harness,ci,val,passes,failing",
    [
        (True, 1.0, 1.0, True, None),
        (False, 1.0, 1.0, False, "develop.harness_passed"),
        (True, 0.0, 1.0, False, "develop.ci_low_above_zero"),
        (True, None, 1.0, False, "develop.ci_low_above_zero"),
        (True, 1.0, 0.0, False, "validate.mean_above_zero"),
        (True, 1.0, None, False, "validate.mean_above_zero"),
    ],
)
def test_each_registered_condition_fails_alone(harness, ci, val, passes, failing):
    v = wc.verdict(harness, ci, val)
    assert v["passes_all_failure_conditions"] is passes
    if failing:
        assert [k for k, x in v.items() if x is False and k != "passes_all_failure_conditions"] == [
            failing
        ]


def test_build_trades_assigns_windows_purges_and_counts_skips(tmp_path):
    start = date(
        2025, 6, 12
    )  # Thursdays 06-12, 06-19, 06-26 (develop), 07-03 (purged), 07-10 (validate)
    snap = make_snapshot(tmp_path, 5, lambda i, f: f, start=start)
    write_expiry(snap, date(2025, 7, 24), date(2025, 7, 18), 25000)
    trades, skips = wc.build_trades(snap, 50, stub_cost)
    assert len(trades["develop"]) == 3 and len(trades["validate"]) == 1
    assert skips["purged"] == 1  # the 07-03 expiry has its entry on 06-27 and straddles the end
    # The 07-24 expiry has no settlement close in the index series, so it is a counted skip.
    assert skips["validate.no_expiry_close"] == 1


def test_a_missing_leg_is_a_counted_skip_not_an_error(tmp_path):
    snap = make_snapshot(tmp_path, 3, lambda i, f: f)
    # Forward 25000 and a straddle of 240 put the short put at 24700, so its long wing is 24650.
    write_expiry(snap, date(2024, 1, 4), date(2023, 12, 29), 25000, drop={(24650, "PE")})
    trades, skips = wc.build_trades(snap, 50, stub_cost)
    assert skips["develop.missing_leg"] == 1 and len(trades["develop"]) == 2


def test_the_delay_stress_fills_at_the_next_bar(tmp_path):
    snap = tmp_path
    write_expiry(snap, date(2024, 1, 4), date(2023, 12, 29), 25000, late_shift=1.0)
    write_static(snap, {date(2024, 1, 4): 25000.0})
    base, _ = wc.build_trades(snap, 50, stub_cost, delay=0)
    late, _ = wc.build_trades(snap, 50, stub_cost, delay=1)
    a, b = base["develop"][0].record, late["develop"][0].record
    # Every leg is 1.0 dearer one bar later. Sold legs bring in more, bought legs cost more.
    assert a["fills"][0]["value_paise"] + 100 * 65 == b["fills"][0]["value_paise"]
    assert (
        a["gross_pnl_paise"] == b["gross_pnl_paise"]
    )  # the two shifts cancel in a 2 sold, 2 bought condor


def run_arm(snap, wing=50, **extra):
    return get_experiment("weekly_iron_condor")(
        {"wing": wing, "n_boot": 300, **extra}, 3, snap
    ).metrics


def test_an_arm_with_a_planted_edge_passes_and_reports_everything_it_should(tmp_path):
    snap = make_snapshot(tmp_path, 104, lambda i, f: f + 20)  # settles near the forward every week
    m = run_arm(snap)
    assert m["develop.n"] >= 70 and m["validate.n"] >= 20 and m["develop.enough_sample"]
    assert m["passes_all_failure_conditions"] is True
    assert m["costs_verified"] is False and "stub" in m["costs_unverified_sources"]
    assert m["spread_is_assumed"] is True and m["exercise_charge_verified"] is False
    assert (
        m["develop.mean_rupees_at_assumed_spread"] > 0 and m["develop.mean_rupees_at_x2_spread"] > 0
    )
    put, call = m["develop.put_side_mean_rupees"], m["develop.call_side_mean_rupees"]
    assert (
        abs(put + call - m["develop.mean_rupees_at_assumed_spread"]) < 0.02
    )  # the decomposition is exact
    assert "develop.mean_rupees_one_bar_later" in m and any(k.startswith("half.2024H1") for k in m)
    assert all(isinstance(v, int | float | str | bool) for v in m.values())


def test_an_arm_that_loses_does_not_pass(tmp_path):
    snap = make_snapshot(tmp_path, 104, lambda i, f: f + (900 if i % 2 else -900))
    m = run_arm(snap)
    assert m["passes_all_failure_conditions"] is False
    assert (
        m["develop.mean_rupees_at_assumed_spread"] < 0 and m["develop.harness_failures"] != "none"
    )


def test_too_few_trades_fail_the_verdict_instead_of_raising(tmp_path):
    snap = make_snapshot(tmp_path, 12, lambda i, f: f + 20)
    m = run_arm(snap)
    assert m["develop.enough_sample"] is False and m["passes_all_failure_conditions"] is False
    assert m["develop.harness_failures"] == "too few trades to judge"


def test_an_empty_validation_window_is_reported_not_raised(tmp_path):
    snap = make_snapshot(tmp_path, 60, lambda i, f: f + 20)  # all develop, no validation expiries
    m = run_arm(snap)
    assert m["validate.n"] == 0 and m["validate.mean_rupees_at_assumed_spread"] == "undefined"
    assert m["validate.mean_above_zero"] is False and m["passes_all_failure_conditions"] is False


def test_the_two_arms_differ_only_in_the_wings(tmp_path):
    snap = make_snapshot(tmp_path, 104, lambda i, f: f + 20)
    a, b = run_arm(snap, 50), run_arm(snap, 100)
    assert a["wing"] == 50 and b["wing"] == 100 and a["develop.n"] == b["develop.n"]
    assert a["develop.mean_rupees_at_assumed_spread"] != b["develop.mean_rupees_at_assumed_spread"]


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"wing": 75},
        {"wing": 50, "n_boot": 0},
        {"wing": 50, "nope": 1},
        {"wing": 50, "delay_stress": "yes"},
    ],
)
def test_bad_params_are_refused_before_a_run(tmp_path, bad):
    assert wc.preflight(bad, 1, make_snapshot(tmp_path, 3, lambda i, f: f)) != []
    with pytest.raises(wc.WeeklyCondorError):
        get_experiment("weekly_iron_condor")(bad, 1, tmp_path)


def test_preflight_is_clean_for_a_good_snapshot_and_flags_holdout_and_gaps(tmp_path):
    snap = make_snapshot(tmp_path / "ok", 4, lambda i, f: f)
    assert wc.preflight({"wing": 50}, 1, snap) == []
    (snap / "SNAPSHOT.json").write_text(json.dumps({"cut_off": "2026-06-30"}))
    assert any("hold-out" in p for p in wc.preflight({"wing": 50}, 1, snap))
    empty = tmp_path / "empty"
    empty.mkdir()
    problems = wc.preflight({"wing": 50}, 1, empty)
    assert any("spread_table" in p for p in problems) and any("no candles" in p for p in problems)


def test_end_to_end_through_the_runner_manifest_preflight_and_reproduce(tmp_path, capsys):
    snap = make_snapshot(tmp_path / "snap", 104, lambda i, f: f + 20)
    work = tmp_path / "work"
    work.mkdir()
    (work / "H-003.yaml").write_text(open("hypotheses/H-003.yaml").read())
    cfg = work / "E.yaml"
    cfg.write_text(
        "hypothesis_id: H-003\nexperiment: weekly_iron_condor\nseed: 3\n"
        "params: {wing: 100, n_boot: 200, delay_stress: true}\n"
        f"data_snapshot: {snap}\ncost_model_version: stub\n"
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
        subprocess.run(["git", "-C", str(work), *args], check=True, capture_output=True)
    base = [
        "--registry",
        str(work / "r.sqlite"),
        "--runs-dir",
        str(work / "runs"),
        "--repo",
        str(work),
    ]
    assert main([*base, "preflight", str(cfg)]) == 0
    assert main([*base, "trials", "H-003"]) == 0
    assert main([*base, "hypothesis", "register", str(work / "H-003.yaml")]) == 0
    assert main([*base, "preflight", str(cfg)]) == 0
    assert main([*base, "trials", "H-003"]) == 0
    assert "0 trial(s) counted" in capsys.readouterr().out  # preflight never counts a trial
    assert main([*base, "run", str(cfg)]) == 0
    run_dir = next((work / "runs").iterdir())
    assert main([*base, "reproduce", str(run_dir)]) == 0
    metrics = json.loads((run_dir / "manifest.json").read_text())["metrics"]
    assert all(isinstance(v, int | float | str | bool) for v in metrics.values())
    assert metrics["wing"] == 100
