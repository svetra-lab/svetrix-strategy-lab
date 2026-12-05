"""EL-001: a forward, append-only log of events, for tests that come later.

The point is that an entry cannot be backfilled: the tool sets the time itself, and the file is
hash-chained, so an edit or an insertion shows. Entries are typed by the owner. Nothing here
collects from any website or exchange (D-110). No price and no outcome is stored: those are looked
up later, for the horizons fixed in the plan (21 and 63 trading sessions after the next tradable
close).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from svetrix_core.common.errors import SvetrixError

from svetrix_lab.weekly_snapshot import _outside_git

KINDS = ("results", "insider", "news", "other")
SCORES = (-2, -1, 0, 1, 2)
_SYMBOL = re.compile(r"^[A-Z0-9&-]{1,20}$")


class EventLogError(SvetrixError):
    """An entry or the log is invalid."""


def _digest(previous: str, entry: dict[str, Any]) -> str:
    body = json.dumps(entry, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256((previous + body).encode("utf-8")).hexdigest()


def read(path: str | Path) -> tuple[list[dict[str, Any]], str]:
    """Every entry and the last hash, after checking the chain."""
    target = Path(path).expanduser()
    if not target.is_file():
        return [], ""
    previous, entries = "", []
    for number, line in enumerate(target.read_text(encoding="utf-8").splitlines(), 1):
        try:
            record = json.loads(line)
            digest = record.pop("hash")
        except (ValueError, KeyError, AttributeError) as exc:
            raise EventLogError(f"line {number} is unreadable") from exc
        if digest != _digest(previous, record):
            raise EventLogError(f"line {number} does not match its hash: the log was changed")
        previous = digest
        entries.append(record)
    return entries, previous


def add(
    path: str | Path,
    *,
    symbol: str,
    kind: str,
    source: str,
    note: str,
    score: int,
    scorer: str,
    now: datetime | None = None,
) -> dict[str, Any]:
    target = Path(path).expanduser()
    _outside_git(target.parent)
    symbol = symbol.strip().upper()
    if not _SYMBOL.match(symbol):
        raise EventLogError(f"symbol {symbol!r} does not look like an NSE symbol")
    if kind not in KINDS:
        raise EventLogError(f"kind must be one of {KINDS}")
    if score not in SCORES:
        raise EventLogError(f"score must be one of {SCORES}")
    for name, value in (("source", source), ("note", note), ("scorer", scorer)):
        if not value.strip():
            raise EventLogError(f"{name} must not be empty")
    entries, previous = read(target)
    entry = {
        "n": len(entries) + 1,
        "seen_at": (now or datetime.now(UTC)).astimezone(UTC).isoformat(timespec="seconds"),
        "symbol": symbol,
        "kind": kind,
        "source": source.strip(),
        "note": note.strip(),
        "score": score,
        "scorer": scorer.strip(),
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {**entry, "hash": _digest(previous, entry)}, sort_keys=True, ensure_ascii=False
            )
            + "\n"
        )
    return entry


def summary(path: str | Path) -> list[str]:
    entries, _ = read(path)
    if not entries:
        return ["the event log is empty"]
    kinds = Counter(e["kind"] for e in entries)
    lines = [
        f"{len(entries)} entries, {entries[0]['seen_at']} to {entries[-1]['seen_at']} (chain ok)",
        "  " + ", ".join(f"{k}: {kinds[k]}" for k in KINDS if kinds[k]),
    ]
    for e in entries[-5:]:
        lines.append(f"  #{e['n']} {e['seen_at'][:10]} {e['symbol']} {e['kind']} {e['score']:+d}")
    return lines
