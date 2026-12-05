from datetime import UTC, datetime

import pytest

from svetrix_lab import event_log as el
from svetrix_lab.cli import main

ENTRY = {
    "symbol": "infy",
    "kind": "results",
    "source": "x",
    "note": "beat",
    "score": 1,
    "scorer": "owner",
}


def test_entries_are_numbered_timed_and_chained(tmp_path):
    log = tmp_path / "e.jsonl"
    first = el.add(log, **ENTRY, now=datetime(2026, 12, 7, 5, 0, tzinfo=UTC))
    el.add(log, **{**ENTRY, "symbol": "TCS"})
    entries, _ = el.read(log)
    assert first["symbol"] == "INFY" and [e["n"] for e in entries] == [1, 2]
    assert first["seen_at"] == "2026-12-07T05:00:00+00:00"
    assert "chain ok" in el.summary(log)[0]


def test_a_changed_or_removed_line_is_detected(tmp_path):
    log = tmp_path / "e.jsonl"
    for symbol in ("A", "B", "C"):
        el.add(log, **{**ENTRY, "symbol": symbol})
    lines = log.read_text().splitlines()
    log.write_text("\n".join([lines[0], lines[2]]) + "\n")
    with pytest.raises(el.EventLogError, match="changed"):
        el.read(log)
    log.write_text("\n".join(lines).replace("beat", "miss") + "\n")
    with pytest.raises(el.EventLogError, match="changed"):
        el.add(log, **ENTRY)


@pytest.mark.parametrize(
    "bad", [{"symbol": "not a symbol"}, {"kind": "rumour"}, {"score": 3}, {"note": " "}]
)
def test_bad_entries_are_refused(tmp_path, bad):
    with pytest.raises(el.EventLogError):
        el.add(tmp_path / "e.jsonl", **{**ENTRY, **bad})


def test_the_log_stays_outside_repositories_and_the_cli_works(tmp_path, capsys):
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    with pytest.raises(Exception, match="git repository"):
        el.add(tmp_path / "repo" / "e.jsonl", **ENTRY)
    base = ["--registry", str(tmp_path / "r.sqlite"), "event"]
    log = ["--log", str(tmp_path / "e.jsonl")]
    add = ["--symbol", "INFY", "--kind", "news", "--source", "s", "--note", "n", "--score", "0"]
    assert main([*base, "add", *log, *add]) == 0
    assert main([*base, "list", *log]) == 0
    assert "INFY" in capsys.readouterr().out
    assert main([*base, "add", *log, "--symbol", "INFY"]) != 0
