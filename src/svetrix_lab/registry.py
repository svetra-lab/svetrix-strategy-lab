"""Run registry: SQLite record of hypotheses and **every** trial, abandoned ones included.

The trial count per hypothesis is the denominator for multiple-testing corrections, so a trial is
recorded *before* it runs. A crash leaves a ``started`` row that still counts. A registered
hypothesis cannot be edited: re-registering it with different content is refused.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from svetrix_core.common.errors import SvetrixError

from svetrix_lab.formats import Hypothesis

_SCHEMA = """
CREATE TABLE IF NOT EXISTS hypotheses (
  id TEXT PRIMARY KEY,
  statement TEXT NOT NULL,
  file_hash TEXT NOT NULL,
  registered_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS trials (
  trial_id INTEGER PRIMARY KEY AUTOINCREMENT,
  hypothesis_id TEXT NOT NULL REFERENCES hypotheses(id),
  trial_number INTEGER NOT NULL,
  run_id TEXT NOT NULL UNIQUE,
  status TEXT NOT NULL CHECK (status IN ('started', 'completed', 'failed')),
  started_at TEXT NOT NULL,
  finished_at TEXT,
  result_hash TEXT,
  UNIQUE (hypothesis_id, trial_number)
);
"""


class RegistryError(SvetrixError):
    """A registry rule was violated."""


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class Registry:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        with closing(self._connect()) as db:
            db.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, isolation_level=None)
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=FULL")
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def register_hypothesis(self, hypothesis: Hypothesis) -> bool:
        """Register a hypothesis. Returns False if the identical file is already registered."""
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT file_hash FROM hypotheses WHERE id = ?", (hypothesis.id,)
            ).fetchone()
            if row is not None:
                if row[0] != hypothesis.file_hash:
                    raise RegistryError(
                        f"{hypothesis.id} is already registered with different content; "
                        "a pre-registered hypothesis cannot be edited. Register a new id."
                    )
                return False
            db.execute(
                "INSERT INTO hypotheses (id, statement, file_hash, registered_at) "
                "VALUES (?, ?, ?, ?)",
                (hypothesis.id, hypothesis.statement, hypothesis.file_hash, _now()),
            )
            return True

    def start_trial(self, hypothesis_id: str, run_id: str) -> int:
        """Record a trial before it runs and return its 1-based number within the hypothesis."""
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                if not db.execute(
                    "SELECT 1 FROM hypotheses WHERE id = ?", (hypothesis_id,)
                ).fetchone():
                    raise RegistryError(f"{hypothesis_id} is not registered; register it first")
                number = db.execute(
                    "SELECT COALESCE(MAX(trial_number), 0) + 1 FROM trials WHERE hypothesis_id = ?",
                    (hypothesis_id,),
                ).fetchone()[0]
                db.execute(
                    "INSERT INTO trials (hypothesis_id, trial_number, run_id, status, started_at) "
                    "VALUES (?, ?, ?, 'started', ?)",
                    (hypothesis_id, number, run_id, _now()),
                )
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise
            return number

    def finish_trial(self, run_id: str, *, completed: bool, result_hash: str | None) -> None:
        status = "completed" if completed else "failed"
        with closing(self._connect()) as db:
            cur = db.execute(
                "UPDATE trials SET status = ?, finished_at = ?, result_hash = ? "
                "WHERE run_id = ? AND status = 'started'",
                (status, _now(), result_hash, run_id),
            )
            if cur.rowcount != 1:
                raise RegistryError(f"no open trial for run {run_id}")

    def trial_count(self, hypothesis_id: str) -> int:
        """All trials for the hypothesis: completed, failed and abandoned (still 'started')."""
        with closing(self._connect()) as db:
            return db.execute(
                "SELECT COUNT(*) FROM trials WHERE hypothesis_id = ?", (hypothesis_id,)
            ).fetchone()[0]

    def trials(self, hypothesis_id: str) -> list[dict[str, str | int | None]]:
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT trial_number, run_id, status, started_at, finished_at, result_hash "
                "FROM trials WHERE hypothesis_id = ? ORDER BY trial_number",
                (hypothesis_id,),
            ).fetchall()
        keys = ("trial_number", "run_id", "status", "started_at", "finished_at", "result_hash")
        return [dict(zip(keys, row, strict=True)) for row in rows]
