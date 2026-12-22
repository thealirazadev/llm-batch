"""Job state in one SQLite file: every request's status, and the batches it went out in.

The file is the job. Re-running against it resumes instead of paying for work twice, so every
change to a request's status commits before the next provider call is made.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Literal

from llm_batch.requests import InputError, Request

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS items (
    id TEXT PRIMARY KEY,
    seq INTEGER NOT NULL,
    digest TEXT NOT NULL,
    params TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'submitting', 'submitted', 'succeeded', 'failed')),
    attempts INTEGER NOT NULL DEFAULT 0,
    tag TEXT,
    batch_id TEXT,
    response TEXT,
    error TEXT
);
CREATE INDEX IF NOT EXISTS items_status ON items (status);
CREATE INDEX IF NOT EXISTS items_batch ON items (batch_id);
"""

OPEN = ("pending", "submitting", "submitted")


Kind = Literal["succeeded", "failed", "retry"]


@dataclass(frozen=True)
class Outcome:
    """What a provider said about one request: succeeded, failed for good, or worth retrying."""

    kind: Kind
    response: dict[str, Any] | None = None
    error: str | None = None


class JobBusy(RuntimeError):
    """Another run holds the job's lock."""


@contextmanager
def exclusive(path: Path) -> Iterator[None]:
    """Hold the job's lock for one run, so overlapping runs cannot send the same requests twice.

    The lock is an OS lock on a file next to the state file, so it goes away with the process
    that held it, even after a crash. Reading the state (``status``) does not take it.
    """
    with path.with_name(path.name + ".lock").open("a+b") as handle:
        try:
            _lock(handle)
        except OSError:
            raise JobBusy(f"another run is working on this job ({path})") from None
        try:
            yield
        finally:
            _unlock(handle)


if sys.platform == "win32":  # pragma: no cover
    import msvcrt

    def _lock(handle: IO[bytes]) -> None:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)

    def _unlock(handle: IO[bytes]) -> None:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _lock(handle: IO[bytes]) -> None:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(handle: IO[bytes]) -> None:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class Store:
    def __init__(self, path: Path) -> None:
        self.db = sqlite3.connect(path, isolation_level=None)
        try:
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.executescript(SCHEMA)
        except BaseException:
            self.db.close()  # not a database, or not one of ours
            raise

    def close(self) -> None:
        self.db.close()

    def bind(self, provider: str, requests: list[Request]) -> None:
        """Tie the file to one provider and add new requests.

        A request already in the job must be byte-for-byte the same: its result (or the batch
        it is waiting in) belongs to the old body. Requests may be added later; none may vanish.
        """
        with self._tx():
            row = self.db.execute("SELECT value FROM meta WHERE key = 'provider'").fetchone()
            if row is None:
                self.db.execute("INSERT INTO meta VALUES ('provider', ?)", (provider,))
            elif row[0] != provider:
                raise InputError(f"this state file belongs to a {row[0]} job, not {provider}")
            known = dict(self.db.execute("SELECT id, digest FROM items").fetchall())
            given = {r.id for r in requests}
            missing = sorted(set(known) - given)
            if missing:
                raise InputError(
                    f"{len(missing)} request(s) in the state file are not in the input "
                    f"(first: '{missing[0]}'); use a new state file for a different job"
                )
            for seq, r in enumerate(requests):
                if r.id in known:
                    if known[r.id] != r.digest:
                        raise InputError(
                            f"request '{r.id}' changed since it was submitted; "
                            "give it a new id or use a new state file"
                        )
                    self.db.execute("UPDATE items SET seq = ? WHERE id = ?", (seq, r.id))
                else:
                    self.db.execute(
                        "INSERT INTO items (id, seq, digest, params) VALUES (?, ?, ?, ?)",
                        (r.id, seq, r.digest, r.body),
                    )

    def pending(self) -> list[Request]:
        rows = self.db.execute("SELECT id, params FROM items WHERE status = 'pending' ORDER BY seq")
        return [Request(rid, json.loads(params)) for rid, params in rows]

    def reserve(self, ids: Iterable[str], tag: str) -> None:
        """Mark requests as about to be sent in the batch ``tag`` names, before it exists."""
        with self._tx():
            self.db.executemany(
                "UPDATE items SET status = 'submitting', tag = ? WHERE id = ?",
                [(tag, rid) for rid in ids],
            )

    def submitting_tags(self) -> list[str]:
        rows = self.db.execute("SELECT DISTINCT tag FROM items WHERE status = 'submitting'")
        return [tag for (tag,) in rows]

    def submitted(self, tag: str, batch_id: str) -> None:
        with self._tx():
            self.db.execute(
                "UPDATE items SET status = 'submitted', batch_id = ?, attempts = attempts + 1"
                " WHERE tag = ? AND status = 'submitting'",
                (batch_id, tag),
            )

    def release(self, tag: str) -> None:
        """The batch for ``tag`` was never created; its requests go back in the queue."""
        with self._tx():
            self.db.execute(
                "UPDATE items SET status = 'pending', tag = NULL"
                " WHERE tag = ? AND status = 'submitting'",
                (tag,),
            )

    def batch(self, batch_id: str) -> list[Request]:
        """The requests still waiting on ``batch_id``."""
        rows = self.db.execute(
            "SELECT id, params FROM items WHERE batch_id = ? AND status = 'submitted' ORDER BY seq",
            (batch_id,),
        )
        return [Request(rid, json.loads(params)) for rid, params in rows]

    def queued(self) -> list[Request]:
        """Every request in a batch that has not finished."""
        rows = self.db.execute("SELECT id, params FROM items WHERE status = 'submitted'")
        return [Request(rid, json.loads(params)) for rid, params in rows]

    def requeue(self, batch_id: str) -> None:
        """Put a batch the provider refused back in the queue, without counting the attempt."""
        with self._tx():
            self.db.execute(
                "UPDATE items SET status = 'pending', tag = NULL, batch_id = NULL,"
                " attempts = attempts - 1 WHERE batch_id = ? AND status = 'submitted'",
                (batch_id,),
            )

    def token_budget(self, key: str) -> int | None:
        """The queued-token budget this job has learned for a model, if a batch was refused."""
        row = self.db.execute("SELECT value FROM meta WHERE key = ?", (_budget_key(key),))
        found = row.fetchone()
        return int(found[0]) if found else None

    def lower_token_budget(self, key: str, tokens: int) -> None:
        with self._tx():
            known = self.token_budget(key)
            if known is None or tokens < known:
                self.db.execute(
                    "INSERT OR REPLACE INTO meta VALUES (?, ?)", (_budget_key(key), str(tokens))
                )

    def open_batches(self) -> list[str]:
        rows = self.db.execute(
            "SELECT DISTINCT batch_id FROM items WHERE status = 'submitted' ORDER BY batch_id"
        )
        return [bid for (bid,) in rows]

    def settle(
        self, batch_id: str, outcomes: dict[str, Outcome], unreported: Outcome, max_attempts: int
    ) -> None:
        """Record a finished batch; ``unreported`` applies to requests it says nothing about."""
        with self._tx():
            rows = self.db.execute(
                "SELECT id, attempts FROM items WHERE batch_id = ? AND status = 'submitted'",
                (batch_id,),
            ).fetchall()
            for rid, attempts in rows:
                outcome = outcomes.get(rid, unreported)
                status: str = outcome.kind
                error = outcome.error
                if status == "retry":
                    status = "failed" if attempts >= max_attempts else "pending"
                    if status == "failed":
                        error = f"gave up after {attempts} attempt(s): {error}"
                response = json.dumps(outcome.response) if outcome.response is not None else None
                self.db.execute(
                    "UPDATE items SET status = ?, response = ?, error = ?, tag = NULL,"
                    " batch_id = CASE WHEN ? = 'pending' THEN NULL ELSE batch_id END"
                    " WHERE id = ?",
                    (status, response, error, status, rid),
                )

    def counts(self) -> dict[str, int]:
        rows = self.db.execute("SELECT status, count(*) FROM items GROUP BY status")
        return dict(rows.fetchall())

    def done(self) -> bool:
        placeholders = ",".join("?" * len(OPEN))
        query = f"SELECT 1 FROM items WHERE status IN ({placeholders}) LIMIT 1"
        return self.db.execute(query, OPEN).fetchone() is None

    def results(self) -> Iterable[dict[str, Any]]:
        rows = self.db.execute("SELECT id, status, response, error FROM items ORDER BY seq")
        for rid, status, response, error in rows:
            line: dict[str, Any] = {"id": rid, "status": status}
            if response is not None:
                line["response"] = json.loads(response)
            if error is not None:
                line["error"] = error
            yield line

    @contextmanager
    def _tx(self) -> Iterator[None]:
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        self.db.execute("COMMIT")


def _budget_key(model: str) -> str:
    return f"token_budget:{model}"
