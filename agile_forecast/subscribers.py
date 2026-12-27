"""Who has asked for alerts, in an SQLite file that only this server's programs can read.

Of a subscriber it has the push address and keys that the browser gave, the
region, threshold and choices, and what they have been told, so that nothing is
sent twice. It has no name, account, usage or IP address.

The visitor writes the settings, through alerts_server.py. The sender writes
only the marks of what was told, and only while the settings they are about
still hold.
"""

import json
import os
import sqlite3
import threading
import time
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path

MOST = 20_000
DAY = 24 * 3600
# An address for which nothing has worked for so long is given up.
GIVEN_UP = 7 * DAY

TABLES = """
CREATE TABLE IF NOT EXISTS subscribers (
    endpoint TEXT PRIMARY KEY,
    p256dh TEXT NOT NULL,
    auth TEXT NOT NULL,
    region TEXT NOT NULL,
    below REAL NOT NULL,
    published INTEGER NOT NULL,
    forecast INTEGER NOT NULL,
    soon INTEGER NOT NULL,
    told_until INTEGER NOT NULL,
    told_days TEXT NOT NULL DEFAULT '[]',
    told_soon INTEGER NOT NULL DEFAULT 0,
    failing_since INTEGER
) WITHOUT ROWID;
"""
FIELDS = "endpoint, p256dh, auth, region, below, published, forecast, soon, told_until, told_days, told_soon, failing_since"


class Full(Exception):
    """There is no room for one more."""


@dataclass(frozen=True)
class Subscriber:
    # Not shown, so that they cannot end up in a log.
    endpoint: str = field(repr=False)
    p256dh: str = field(repr=False)
    auth: str = field(repr=False)
    region: str
    below: float
    published: bool
    forecast: bool
    # Minutes before a spell starts, or 0.
    soon: int
    # The end of the last published half hour they were checked against.
    told_until: int
    # Days, as 2026-12-27, that they were told may be below by the forecast.
    told_days: tuple
    # The start of the last spell they were told of just before it.
    told_soon: int
    failing_since: int | None

    def settings(self):
        return {"region": self.region, "below": self.below, "published": self.published, "forecast": self.forecast, "soon": self.soon}


def _subscriber(row):
    endpoint, p256dh, auth, region, below, published, forecast, soon, told_until, told_days, told_soon, failing_since = row
    return Subscriber(endpoint, p256dh, auth, region, below, bool(published), bool(forecast), soon, told_until, tuple(json.loads(told_days)), told_soon, failing_since)


class Subscribers:
    """One connection, which threads share by turns."""

    def __init__(self, path):
        # SQLite gives the files it makes beside this one the same mode. One that is there
        # is not opened here, as closing it again would undo SQLite's own locks.
        with suppress(FileExistsError):
            os.close(os.open(Path(path), os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600))
        self.lock = threading.Lock()
        self.db = sqlite3.connect(path, timeout=5, isolation_level=None, check_same_thread=False)
        # What is deleted is overwritten.
        self.db.execute("PRAGMA secure_delete = ON")
        # Of two programs that start together one may be refused, and SQLite does not wait for this by itself.
        until = time.monotonic() + 10
        while True:
            try:
                self.db.execute("PRAGMA journal_mode = WAL")
                self.db.executescript(TABLES)
                break
            except sqlite3.OperationalError:
                if time.monotonic() > until:
                    raise
                time.sleep(0.05)

    def close(self):
        self.db.close()

    @contextmanager
    def writing(self):
        """All of it or nothing, with nobody else writing in the meantime."""
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                yield self.db
                self.db.execute("COMMIT")
            finally:
                if self.db.in_transaction:
                    self.db.execute("ROLLBACK")

    def count(self):
        with self.lock:
            return self.db.execute("SELECT count(*) FROM subscribers").fetchone()[0]

    def tidy(self):
        """Empties SQLite's log of changes, where what was deleted would stay for a while."""
        with self.lock:
            self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def find(self, endpoint):
        with self.lock:
            row = self.db.execute(f"SELECT {FIELDS} FROM subscribers WHERE endpoint = ?", (endpoint,)).fetchone()
        return row and _subscriber(row)

    def all(self):
        with self.lock:
            rows = self.db.execute(f"SELECT {FIELDS} FROM subscribers").fetchall()
        return [_subscriber(row) for row in rows]

    # -------------------------------------------------------- for the visitor

    def put(self, endpoint, p256dh, auth, settings, known_until, most=MOST):
        """Creates or replaces. Nobody is told of what the site already shows, up to `known_until`, when they or their region are new."""
        region, below = settings["region"], settings["below"]
        choices = [settings[name] for name in ("published", "forecast", "soon")]
        with self.writing() as db:
            before = db.execute("SELECT region, below FROM subscribers WHERE endpoint = ?", (endpoint,)).fetchone()
            if before is None:
                if db.execute("SELECT count(*) FROM subscribers").fetchone()[0] >= most:
                    raise Full
                db.execute(
                    "INSERT INTO subscribers (endpoint, p256dh, auth, region, below, published, forecast, soon, told_until) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (endpoint, p256dh, auth, region, below, *choices, known_until),
                )
                return
            db.execute(
                "UPDATE subscribers SET p256dh = ?, auth = ?, region = ?, below = ?, published = ?, forecast = ?, soon = ? WHERE endpoint = ?",
                (p256dh, auth, region, below, *choices, endpoint),
            )
            if before != (region, below):
                db.execute("UPDATE subscribers SET told_days = '[]' WHERE endpoint = ?", (endpoint,))
            if before[0] != region:
                db.execute("UPDATE subscribers SET told_until = ?, told_soon = 0 WHERE endpoint = ?", (known_until, endpoint))

    def delete(self, endpoint):
        with self.writing() as db:
            db.execute("DELETE FROM subscribers WHERE endpoint = ?", (endpoint,))

    # -------------------------------------------------------- for the sender

    def tell(self, told):
        """Keeps what subscribers were told: pairs of one as it was read, and its new marks.

        The settings may have changed since. Marks about another region are of no
        use then, nor are days that may be below another threshold.
        """
        with self.writing() as db:
            for before, marks in told:
                where = (before.endpoint, before.region)
                if "told_until" in marks:
                    db.execute("UPDATE subscribers SET told_until = max(told_until, ?) WHERE endpoint = ? AND region = ?", (marks["told_until"], *where))
                if "told_soon" in marks:
                    db.execute("UPDATE subscribers SET told_soon = max(told_soon, ?) WHERE endpoint = ? AND region = ?", (marks["told_soon"], *where))
                if "told_days" in marks:
                    days = json.dumps(marks["told_days"])
                    db.execute("UPDATE subscribers SET told_days = ? WHERE endpoint = ? AND region = ? AND below = ?", (days, *where, before.below))

    def worked(self, endpoint):
        with self.writing() as db:
            db.execute("UPDATE subscribers SET failing_since = NULL WHERE endpoint = ? AND failing_since IS NOT NULL", (endpoint,))

    def failed(self, endpoint, now, may_give_up=True):
        """Whether this was one failure too many, and the subscriber is gone."""
        with self.writing() as db:
            db.execute("UPDATE subscribers SET failing_since = coalesce(failing_since, ?) WHERE endpoint = ?", (now, endpoint))
            return may_give_up and db.execute("DELETE FROM subscribers WHERE endpoint = ? AND failing_since <= ?", (endpoint, now - GIVEN_UP)).rowcount > 0
