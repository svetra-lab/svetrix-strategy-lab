import json
from datetime import date

import polars as pl
import pytest

from svetrix_lab import weekly_snapshot as ws


def make_sources(tmp_path):
    rec = tmp_path / "recorded" / "candles" / "underlying=NIFTY"
    layout = {
        "2025-12-24": ["2025-12-18", "2025-12-19", "2025-12-22", "2025-12-23", "2025-12-24"],
        "2025-12-30": ["2025-12-24", "2025-12-26", "2025-12-29", "2025-12-30"],
        "2026-01-06": ["2025-12-31", "2026-01-01", "2026-01-02", "2026-01-05", "2026-01-06"],
        "2026-01-13": ["2026-01-07", "2026-01-13"],
    }
    for expiry, days in layout.items():
        folder = rec / f"expiry={expiry}"
        folder.mkdir(parents=True)
        for d in days:
            pl.DataFrame({"symbol": ["x"], "close": [1.0]}).write_parquet(
                folder / f"trade_date={d}.parquet"
            )
    idx = tmp_path / "store" / "index_daily" / "series=nifty50-price"
    idx.mkdir(parents=True)
    days = [
        date(2025, 12, 29),
        date(2025, 12, 30),
        date(2025, 12, 31),
        date(2026, 1, 1),
        date(2026, 1, 2),
    ]
    pl.DataFrame({"date": days, "close": [1.0, 2.0, 3.0, 99.0, 99.0]}).write_parquet(
        idx / "part.parquet"
    )
    table = tmp_path / "spread_table.json"
    table.write_text('{"version": 1}')
    return tmp_path / "recorded", tmp_path / "store" / "index_daily", table


def test_nothing_after_the_cut_off_reaches_the_snapshot(tmp_path):
    rec, idx, table = make_sources(tmp_path)
    out = tmp_path / "snap"
    report = ws.prepare(rec, idx, table, out)
    files = sorted(
        p.relative_to(out).as_posix() for p in out.rglob("*.parquet") if "candles" in p.parts
    )
    assert report["expiries"] == 2 and report["last_expiry"] == "2025-12-30"
    assert report["candle_files"] == 9 and len(files) == 9
    assert all("2026" not in f for f in files)
    # An expiry that ends after the cut-off is left out whole, including its December sessions.
    assert not (out / "candles" / "underlying=NIFTY" / "expiry=2026-01-06").exists()
    assert report["candle_files_left_out_after_cut_off"] == 5 + 2
    px = pl.read_parquet(out / "index_daily" / "series=nifty50-price" / "part.parquet")
    assert (
        px["date"].max() == date(2025, 12, 31)
        and px.height == 3
        and 99.0 not in px["close"].to_list()
    )
    assert report["index_last_date"] == "2025-12-31"


def test_copied_candle_bytes_are_unchanged_and_the_spread_table_is_copied(tmp_path):
    rec, idx, table = make_sources(tmp_path)
    ws.prepare(rec, idx, table, tmp_path / "snap")
    src = (
        rec / "candles" / "underlying=NIFTY" / "expiry=2025-12-24" / "trade_date=2025-12-18.parquet"
    )
    dst = (
        tmp_path
        / "snap"
        / "candles"
        / "underlying=NIFTY"
        / "expiry=2025-12-24"
        / "trade_date=2025-12-18.parquet"
    )
    assert src.read_bytes() == dst.read_bytes()
    assert (tmp_path / "snap" / "spread_table.json").read_text() == table.read_text()


def test_same_inputs_give_the_same_snapshot_hash_and_no_timestamp_is_written(tmp_path):
    from svetrix_core.common.hashing import hash_snapshot

    rec, idx, table = make_sources(tmp_path)
    ws.prepare(rec, idx, table, tmp_path / "a")
    ws.prepare(rec, idx, table, tmp_path / "b")
    assert hash_snapshot(tmp_path / "a") == hash_snapshot(tmp_path / "b")
    text = (tmp_path / "a" / "SNAPSHOT.json").read_text()
    assert "T" not in json.loads(text)["cut_off"] and "written" not in text


def test_refuses_a_non_empty_target_a_missing_source_and_a_repo(tmp_path):
    rec, idx, table = make_sources(tmp_path)
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "x").write_text("x")
    with pytest.raises(ws.SnapshotError, match="not empty"):
        ws.prepare(rec, idx, table, tmp_path / "full")
    with pytest.raises(ws.SnapshotError, match="no candles"):
        ws.prepare(tmp_path / "nope", idx, table, tmp_path / "snap2")
    with pytest.raises(ws.SnapshotError, match="no NIFTY 50"):
        ws.prepare(rec, tmp_path / "nope", table, tmp_path / "snap3")
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    with pytest.raises(ws.SnapshotError, match="git repository"):
        ws.prepare(rec, idx, table, tmp_path / "repo" / "snap")


def test_cli_prepares_the_snapshot(tmp_path, capsys):
    from svetrix_lab.cli import main

    rec, idx, table = make_sources(tmp_path)
    args = [
        "--registry",
        str(tmp_path / "r.sqlite"),
        "prepare-weekly-snapshot",
        "--recorded",
        str(rec),
        "--index-store",
        str(idx),
        "--spread-table",
        str(table),
        "--out",
        str(tmp_path / "snap"),
    ]
    assert main(args) == 0
    assert "expiries: 2" in capsys.readouterr().out
    assert main(args) == 2  # the target is no longer empty
