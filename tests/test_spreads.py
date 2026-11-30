from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

from svetrix_lab import spreads as sp


def write_depth(root: Path, rows, day="2026-11-30", name="a.parquet"):
    """rows: (instrument, second, bid, ask). Writes level-1 bid and ask rows per snapshot."""
    out = []
    for inst, sec, bid, ask in rows:
        ts = datetime(2026, 11, 30, 4, 0, sec % 60, tzinfo=UTC)
        out.append((ts, inst, "bid", 1, bid, 100))
        out.append((ts, inst, "ask", 1, ask, 100))
        out.append((ts, inst, "bid", 2, bid - 0.05, 100))  # deeper levels must be ignored
    df = pl.DataFrame(
        out,
        schema=["received_ts", "instrument_key", "side", "level", "price", "quantity"],
        orient="row",
    )
    folder = root / f"trade_date={day}"
    folder.mkdir(parents=True, exist_ok=True)
    df.write_parquet(folder / name)


def test_band_index_edges():
    assert sp.band_index(0.05) == 0 and sp.band_index(1.99) == 0
    assert sp.band_index(2.0) == 1 and sp.band_index(4.95) == 1
    assert sp.band_index(5.0) == 2 and sp.band_index(199.0) == 6
    assert sp.band_index(200.0) == 7 and sp.band_index(5000.0) == 7
    with pytest.raises(sp.SpreadError):
        sp.band_index(0.0)


def test_depth_to_pairs_known_answer_and_sanity_filter(tmp_path):
    write_depth(
        tmp_path,
        [
            ("A", 1, 7.0, 7.4),
            ("A", 2, 7.1, 7.5),
            ("B", 3, 0.0, 1.0),
            ("C", 4, 5.0, 5.0),
            ("D", 5, 9.0, 8.0),
        ],
    )
    pairs, sessions = sp.quotes_from_depth(tmp_path)
    assert sessions == ["2026-11-30"]
    mids, halves = zip(
        *sorted(pairs), strict=True
    )  # zero bid, locked and crossed books are dropped
    assert list(mids) == pytest.approx([7.2, 7.3]) and list(halves) == pytest.approx([0.2, 0.2])


def test_build_table_medians_and_counts():
    pairs = [(6.0, 0.1)] * 3 + [(6.0, 0.3)] * 2 + [(30.0, 0.5)]
    t = sp.build_table(pairs, ["2026-11-30"])
    band = t["bands"][2]
    assert (
        band["n"] == 5
        and band["median_half_spread"] == 0.1
        and band["low"] == 5.0
        and band["high"] == 10.0
    )
    assert (
        t["bands"][4]["n"] == 1
        and t["bands"][0]["n"] == 0
        and t["bands"][0]["median_half_spread"] is None
    )
    assert t["bands"][-1]["high"] is None and t["n_quotes"] == 6


def test_a_populated_band_uses_its_own_median():
    t = sp.build_table([(6.0, 0.2)] * 40, ["d"])
    assert sp.half_spread_points(t, 7.0) == (0.2, 2, 2)


def test_a_thin_band_borrows_the_nearest_populated_one_and_ties_take_the_wider():
    pairs = (
        [(3.0, 0.10)] * 40 + [(15.0, 0.30)] * 40 + [(6.0, 0.9)] * 3
    )  # band 1 and 3 populated, band 2 thin
    t = sp.build_table(pairs, ["d"])
    hs, want, used = sp.half_spread_points(t, 6.0)
    assert want == 2 and used == 3 and hs == 0.30  # bands 1 and 3 are equally near, the wider wins
    assert sp.half_spread_points(t, 400.0)[1:] == (7, 3)  # far above: nearest populated band


def test_no_usable_band_is_an_error():
    t = sp.build_table([(6.0, 0.2)] * 5, ["d"])
    with pytest.raises(sp.SpreadError, match="enough"):
        sp.half_spread_points(t, 6.0)
    with pytest.raises(sp.SpreadError):
        sp.build_table([], ["d"])


def test_table_round_trip_and_layout_check(tmp_path):
    t = sp.build_table([(6.0, 0.2)] * 40, ["2026-11-30"])
    sp.write_table(t, tmp_path / "t.json")
    assert sp.read_table(tmp_path / "t.json") == t
    (tmp_path / "bad.json").write_text('{"version": 9}')
    with pytest.raises(sp.SpreadError):
        sp.read_table(tmp_path / "bad.json")
    with pytest.raises(sp.SpreadError):
        sp.read_table(tmp_path / "missing.json")
    with pytest.raises(sp.SpreadError, match="no depth"):
        sp.quotes_from_depth(tmp_path / "nothing")


def test_cli_builds_the_table_and_refuses_a_repo(tmp_path, capsys):
    from svetrix_lab.cli import main

    depth = tmp_path / "depth"
    write_depth(depth, [("A", i, 7.0, 7.4) for i in range(40)])
    out = tmp_path / "out" / "spread_table.json"
    out.parent.mkdir()
    assert (
        main(
            [
                "--registry",
                str(tmp_path / "r.sqlite"),
                "build-spread-table",
                str(depth),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    text = capsys.readouterr().out
    assert "40 quotes from 1 session(s)" in text and "too thin" in text  # the other bands are empty
    assert sp.read_table(out)["bands"][2]["n"] == 40
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    bad = [
        "--registry",
        str(tmp_path / "r.sqlite"),
        "build-spread-table",
        str(depth),
        "--out",
        str(tmp_path / "repo" / "t.json"),
    ]
    assert main(bad) == 2
