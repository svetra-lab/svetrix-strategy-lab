import io
import math
import random
import statistics
import zipfile
from datetime import date, timedelta
from pathlib import Path

import polars as pl
import pytest

from svetrix_lab import low_volatility as lv
from svetrix_lab import stock_data as sd
from svetrix_lab import stock_momentum as sm
from svetrix_lab import stock_snapshot as ss
from svetrix_lab.experiments import get_experiment


def weekdays(start, end):
    d = start
    while d <= end:
        if d.weekday() < 5:
            yield d
        d += timedelta(days=1)


def bhavcopy(path, day, symbols, new=False):
    out = io.StringIO()
    if new:
        out.write("TradDt,ISIN,TckrSymb,SctySrs\n")
        for s, series, isin in symbols:
            out.write(f"{day.isoformat()},{isin},{s},{series}\n")
    else:
        out.write("SYMBOL,SERIES,ISIN,TIMESTAMP\n")
        for s, series, isin in symbols:
            out.write(f"{s},{series},{isin},{day:%d-%b-%Y}\n")
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(path.name.removesuffix(".zip"), out.getvalue())


ROWS = [("AAA", "EQ", "INE001"), ("FUND", "EQ", "INF002"), ("DEBT", "GB", "INE003")]


@pytest.mark.parametrize("new", [False, True])
def test_bhavcopy_keeps_eq_company_shares_in_both_formats(tmp_path, new):
    path = tmp_path / "x.csv.zip"
    bhavcopy(path, date(2024, 6, 28), ROWS, new)
    assert sd.read_bhavcopy(path) == (date(2024, 6, 28), ["AAA"])


def test_a_rename_is_followed_both_ways_and_old_changes_are_ignored():
    renames = [
        sd.Rename("OLD", "MID", date(2021, 5, 1)),
        sd.Rename("MID", "NEW", date(2023, 5, 1)),
        sd.Rename("ANCIENT", "OLD", date(2010, 1, 1)),
    ]
    parts = sd.chain("MID", date(2022, 1, 1), renames)
    assert [p[0] for p in parts] == ["OLD", "MID", "NEW"]
    assert parts[0][2] == date(2021, 4, 30) and parts[1][1] == date(2021, 5, 1)
    assert sd.chain("NEW", date(2024, 1, 1), renames) == parts
    assert sd.chain("SOLO", date(2024, 1, 1), renames) == [("SOLO", sd.FIRST_DAY, sd.LAST_DAY)]


def test_action_factors():
    assert (
        ss.action_factor(
            "Face Value Split (Sub-Division) - From Rs 10/- Per Share To Re 1/- Per Share"
        )
        == 10
    )
    assert (
        ss.action_factor("Face Value Split (Sub-Division) - From Rs 10 Per Share To Rs 2 Per Share")
        == 5
    )
    assert ss.action_factor("Bonus 1:1") == 2 and ss.action_factor(" Bonus  1:4") == 1.25
    # NSE writes some with a hyphen; bonuses paid in debentures or preference shares stay unread
    assert ss.action_factor("Bonus- 1:2") == 1.5
    assert ss.action_factor("Scheme Of Arrangement - Bonus Ncrps 1:10") is None
    assert ss.action_factor("Bonus - 1 Debenture For 1 Equity Share Held") is None
    assert (
        ss.action_factor("Consolidation Of Equity Shares From Re 1 Per Share To Rs 10 Per Share")
        == 0.1
    )
    assert ss.action_factor("Annual General Meeting") is None


def test_an_action_is_applied_only_if_the_prices_show_it():
    days = list(weekdays(date(2021, 1, 4), date(2021, 1, 15)))
    raw = {d: (1000.0 if d < days[5] else 200.0) for d in days}
    adjusted, applied, ignored = ss.adjust(raw, [(days[5], 5.0)])
    assert applied and not ignored and set(adjusted.values()) == {200.0}
    already = {d: 200.0 for d in days}
    adjusted, applied, ignored = ss.adjust(already, [(days[5], 5.0)])
    assert ignored and not applied and set(adjusted.values()) == {200.0}
    assert ss.unexplained({days[0]: 100.0, days[1]: 55.0}) == [(days[1], -0.45)]
    assert ss.unexplained({days[0]: 100.0, days[1]: 135.0}) == []


def test_the_fetch_never_asks_beyond_2025_resumes_and_records_empties(tmp_path):
    asked = []

    def get(path, params):
        asked.append((params["groww_symbol"], params["end_time"][:10]))
        if params["groww_symbol"] == "NSE-GONE":
            return {"candles": []}
        return {"candles": [["2021-01-04T00:00:00", None, 1, 1, 100.0, 10, None]]}

    counts = sd.fetch_all(get, ["AAA", "GONE"], tmp_path, report=lambda m: None)
    assert counts["fetched"] == 2 and counts["empty"] == 1
    assert max(end for _, end in asked) == "2025-12-31"
    again = sd.fetch_all(get, ["AAA", "GONE"], tmp_path, report=lambda m: None)
    assert again["skipped"] == 2
    assert sd.read_prices(tmp_path, "AAA") == {date(2021, 1, 4): (100.0, 10.0)}


def test_charges_known_answers():
    buy = 6_000
    expected_buy = 6 + 6000 * 0.0000307 + 6000 * 0.000001
    assert sm.charges("buy", buy) == pytest.approx(expected_buy * 1.18 + 6000 * 0.00015 + 6)
    sell = 3_000
    base = 5 + 3000 * 0.0000307 + 3000 * 0.000001 + 20
    assert sm.charges("sell", sell) == pytest.approx(base * 1.18 + 3)


def hand_panel(series, members_at=0):
    """``series`` maps a name to its price list; value is large enough to rank."""
    n = max(len(v) for v in series.values())
    dates = list(weekdays(date(2021, 1, 1), date(2023, 12, 31)))[:n]
    adj = {k: {i: p for i, p in enumerate(v) if p is not None} for k, v in series.items()}
    return sm.Panel(
        dates,
        adj,
        adj,
        {k: {i: 1.0 for i in v} for k, v in adj.items()},
        {members_at: list(series)},
        {},
        [100.0] * n,
    )


def test_the_first_purchase_is_the_session_after_the_decision_in_equal_whole_shares():
    names = [f"S{i:02d}" for i in range(20)]
    panel = hand_panel({n: [100.0] * 5 for n in names})
    result = sm.simulate(panel, {1: (names, names)})
    assert result.holdings == [0, 0, 15, 15, 15]
    assert result.returns[1] == 0 and result.returns[2] < 0  # slippage and charges
    shares = int((sm.CAPITAL / 15) // 100.1)
    while shares * 100.1 + sm.charges("buy", shares * 100.1) > sm.CAPITAL / 15:
        shares -= 1
    assert result.traded == pytest.approx(15 * shares * 100.1)


def test_a_held_name_stays_until_it_ranks_below_23():
    names = [f"S{i:02d}" for i in range(40)]
    panel = hand_panel({n: [100.0] * 8 for n in names})
    first = names
    kept = names[1:23] + [names[0]] + names[23:]  # S00 now ranks 23rd
    dropped = names[1:24] + [names[0]] + names[24:]  # S00 now ranks 24th
    stays = sm.simulate(panel, {0: (names, first), 3: (names, kept)})
    leaves = sm.simulate(panel, {0: (names, first), 3: (names, dropped)})
    assert leaves.traded > stays.traded


def test_a_name_that_stops_trading_is_sold_at_a_haircut_after_20_sessions():
    names = [f"S{i:02d}" for i in range(15)]
    series = {n: [100.0] * 30 for n in names}
    series["S00"] = [100.0] * 4 + [None] * 26
    result = sm.simulate(hand_panel(series), {0: (names, names)})
    assert result.stopped_names == 1 and result.holdings[-1] == 14
    total = sm.simulate(hand_panel(series), {0: (names, names)}, haircut=1.0)
    assert total.values[-1] < result.values[-1]


def test_a_split_does_not_change_the_value_of_a_holding():
    names = [f"S{i:02d}" for i in range(15)]
    panel = hand_panel({n: [100.0] * 8 for n in names})
    panel.close = {n: {i: (500.0 if i < 4 else 100.0) for i in range(8)} for n in names}
    result = sm.simulate(panel, {0: (names, names)})
    assert result.returns[4] == pytest.approx(0.0)


def write_world(tmp_path, n_names=230, seed=5):
    """Synthetic raw files, price files and index store for a full 2020 to 2025 run."""
    rng = random.Random(seed)
    days = list(weekdays(date(2020, 1, 1), date(2025, 12, 31)))
    raw, prices, store = (
        tmp_path / "raw",
        tmp_path / "prices",
        tmp_path / "store" / "series=nifty50-tri",
    )
    raw.mkdir(), prices.mkdir(), store.mkdir(parents=True)
    names = [f"C{i:03d}" for i in range(n_names)]
    for name in names:
        level, closes = 100.0 + rng.random() * 50, []
        drift = rng.uniform(-0.0004, 0.0010)
        for _ in days:
            level *= math.exp(drift + rng.gauss(0, 0.012))
            closes.append(level)
        pl.DataFrame(
            {"date": days, "close": closes, "volume": [1e5 + rng.random() * 1e4] * len(days)}
        ).write_parquet(prices / f"{name}.parquet")
    rebalance = []
    for year, month in (
        [(2020, 12)] + [(y, m) for y in range(2021, 2025) for m in (6, 12)] + [(2025, 6)]
    ):
        rebalance.append(max(d for d in days if d.year == year and d.month == month))
    for d in rebalance:
        bhavcopy(raw / f"cm{d:%d%b%Y}.csv.zip", d, [(n, "EQ", f"INE{n}") for n in names])
    (raw / "symbolchange.csv").write_text(
        "NAME OF THE COMPANY,OLD SYMBOL,NEW SYMBOL,EFFECTIVE DATE\n"
    )
    actions = raw / "ca.csv"
    actions.write_text(
        '﻿"SYMBOL","SERIES","PURPOSE","EX-DATE"\n"C000","EQ","Bonus 1:1","15-Mar-2023"\n',
        encoding="utf-8",
    )
    level, tri = 1000.0, []
    for _ in days:
        level *= math.exp(0.0004 + rng.gauss(0, 0.008))
        tri.append(level)
    pl.DataFrame({"date": days, "tri": tri}).write_parquet(store / "part.parquet")
    return raw, prices, tmp_path / "store", actions


def test_snapshot_and_run_end_to_end(tmp_path):
    raw, prices, store, actions = write_world(tmp_path)
    report = ss.prepare(raw, prices, store, actions, tmp_path / "snap")
    assert report["companies"] == 230 and len(report["rebalance_dates"]) == 10
    snap = tmp_path / "snap"
    assert sm.preflight({}, 1, snap) == []
    m = get_experiment("stock_momentum")({}, 21, snap).metrics
    assert m["rebalances"] == 10 and m["smallest_universe"] == 200
    assert m["develop.average_holdings"] == pytest.approx(15, abs=0.2)
    assert m["charges_rupees"] > 0 and "develop.psr_against_nifty" in m
    keys = [
        k
        for k, v in m.items()
        if isinstance(v, bool) and k.startswith(("develop.", "validate.", "stress."))
    ]
    assert len(keys) == 7 and m["passes_all_failure_conditions"] == all(m[k] for k in keys)
    assert m["develop.strategy.sharpe"] > 0  # the synthetic world has persistent drifts


def test_ranking_uses_nothing_after_the_decision_day(tmp_path):
    raw, prices, store, actions = write_world(tmp_path)
    ss.prepare(raw, prices, store, actions, tmp_path / "snap")
    panel = sm.read_inputs(tmp_path / "snap")
    i = sorted(panel.members)[2]
    before = sm.ranking(panel, i, sm.universe(panel, i))
    for name in panel.adj:
        for j in list(panel.adj[name]):
            if j > i:
                panel.adj[name][j] *= 3
                panel.value[name][j] *= 7
    assert sm.ranking(panel, i, sm.universe(panel, i)) == before


def test_preflight_reports_missing_pieces_and_prepare_refuses_an_unfetched_symbol(tmp_path):
    raw, prices, store, actions = write_world(tmp_path, n_names=60)
    ss.prepare(raw, prices, store, actions, tmp_path / "snap")
    problems = sm.preflight({}, 1, tmp_path / "snap")
    assert any("need 200" in p for p in problems)
    assert any("no params" in p for p in sm.preflight({"n": 1}, 1, tmp_path / "snap"))
    (prices / "C001.parquet").unlink()
    with pytest.raises(ss.StockSnapshotError, match="not been fetched"):
        ss.prepare(raw, prices, store, actions, tmp_path / "snap2")


def test_the_shipped_config_matches_the_hypothesis():
    from svetrix_lab.formats import load_experiment_config, load_hypothesis

    root = Path(__file__).resolve().parent.parent
    assert load_hypothesis(root / "hypotheses" / "H-021.yaml").id == "H-021"
    cfg = load_experiment_config(root / "experiments" / "E-021.yaml")
    assert cfg.hypothesis_id == "H-021" and cfg.experiment == "stock_momentum" and cfg.params == {}


# H-022: low volatility, on the same synthetic world


def zigzag(step, n=260):
    return [100.0 * (1 + step * (i % 2)) for i in range(n)]


def test_the_calmest_name_ranks_first_and_a_flat_one_is_not_ranked():
    panel = hand_panel({"WILD": zigzag(0.05), "CALM": zigzag(0.01), "FLAT": zigzag(0.0)})
    assert lv.ranking(panel, 255, ["WILD", "CALM", "FLAT"]) == ["CALM", "WILD"]


def test_volatility_looks_only_at_the_last_251_sessions():
    early = zigzag(0.2, 40) + zigzag(0.001, 300)
    steady = zigzag(0.01, 340)
    panel = hand_panel({"WAS_WILD": early, "STEADY": steady})
    assert lv.ranking(panel, 330, ["STEADY", "WAS_WILD"]) == ["WAS_WILD", "STEADY"]


def test_excess_takes_off_six_percent_a_year():
    daily = -lv.excess([0.0])[0]
    assert (1 + daily) ** 252 == pytest.approx(1.06, abs=1e-3)
    assert statistics.fmean(lv.excess([daily, daily])) == pytest.approx(0.0)


def test_each_failure_condition_is_judged_on_its_own():
    mine = {"develop": {"sharpe": 1.0, "max_drawdown": 0.10}, "validate": {"sharpe": 1.0}}
    index = {"develop": {"sharpe": 0.5, "max_drawdown": 0.16}, "validate": {"sharpe": 0.5}}
    assert all(lv.conditions(mine, index, 0.7, 0.9, 0.9).values())
    equal_drawdown = {**mine, "develop": {"sharpe": 1.0, "max_drawdown": 0.16}}
    failed = lv.conditions(equal_drawdown, index, 1.0, 0.5, 0.9)
    assert [k for k, v in failed.items() if not v] == [
        "develop.sharpe_above_equal_weight",
        "develop.drawdown_below_nifty",
        "stress.shifted_execution_keeps_sign",
    ]


def test_low_volatility_end_to_end(tmp_path):
    raw, prices, store, actions = write_world(tmp_path)
    ss.prepare(raw, prices, store, actions, tmp_path / "snap")
    snap = tmp_path / "snap"
    assert lv.preflight({}, 1, snap) == []
    assert any("no params" in p for p in lv.preflight({"n": 1}, 1, snap))
    m = get_experiment("low_volatility")({}, 22, snap).metrics
    assert m["rebalances"] == 10 and m["develop.average_holdings"] == pytest.approx(15, abs=0.2)
    assert m["develop.strategy.sharpe"] < m["develop.strategy.sharpe_zero_rate"]
    assert m["turnover_percent"] > 0 and "year.2025.equal_weight_percent" in m
    keys = [
        k
        for k, v in m.items()
        if isinstance(v, bool) and k.startswith(("develop.", "validate.", "stress."))
    ]
    assert len(keys) == 6 and m["passes_all_failure_conditions"] == all(m[k] for k in keys)


def test_low_volatility_uses_nothing_after_the_decision_day(tmp_path):
    raw, prices, store, actions = write_world(tmp_path)
    ss.prepare(raw, prices, store, actions, tmp_path / "snap")
    panel = sm.read_inputs(tmp_path / "snap")
    i = sorted(panel.members)[2]
    before = lv.decisions(panel)[i]
    for name in panel.adj:
        for j in list(panel.adj[name]):
            if j > i:
                panel.adj[name][j] *= 1 + (j % 3)
                panel.value[name][j] *= 7
    assert lv.decisions(panel)[i] == before


def test_the_h022_config_matches_the_hypothesis():
    from svetrix_lab.formats import load_experiment_config, load_hypothesis

    root = Path(__file__).resolve().parent.parent
    assert load_hypothesis(root / "hypotheses" / "H-022.yaml").id == "H-022"
    cfg = load_experiment_config(root / "experiments" / "E-022.yaml")
    assert cfg.hypothesis_id == "H-022" and cfg.experiment == "low_volatility" and cfg.params == {}
