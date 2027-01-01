"""Who has asked for alerts, in an SQLite file that only this server's programs can read.

Of a subscriber it has the push address and keys that the browser gave, the
region, tariff, threshold and choices, and what they have been told, so that nothing is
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
FIELDS = "endpoint, p256dh, auth, region, below, published, forecast, soon, told_until, told_days, told_soon, failing_since, tariff, told_free"
# What alerts can be about, by the site's names for them.
AGILE = "agile"
TARIFFS = (AGILE, "freephaseDynamic", "freephaseStatic")
# Columns that the first version did not have.
ADDED = {"tariff": f"TEXT NOT NULL DEFAULT '{AGILE}'", "told_free": "TEXT NOT NULL DEFAULT '[]'"}


class Full(Exception):
    """There is no room for one more."""


@dataclass(frozen=True)
class Subscriber:
    # Not shown, so that they cannot end up in a log.
    endpoint: str = field(repr=False)
    p256dh: str = field(repr=False)
    auth: str = field(repr=False)
    region: str
    # Of no use for FreePhase Static, whose alerts are only about free hours. Those of Dynamic are always about them too.
    below: float
    published: bool
    forecast: bool
    # Minutes before a spell starts, or 0.
    soon: int
    # The end of the last published half hour they were checked against.
    told_until: int
    # Days, as 2026-12-27, that they were told may be below by the forecast, or as "2026-12-27 free" that may have free hours.
    told_days: tuple
    # The start of the last spell they were told of just before it.
    told_soon: int
    failing_since: int | None
    tariff: str = AGILE
    # The start and end of each spell of free hours of EDF's that they were told of, or saw on the site.
    told_free: tuple = ()

    def settings(self):
        return {"region": self.region, "tariff": self.tariff, "below": self.below, "published": self.published, "forecast": self.forecast, "soon": self.soon}


def _prices_of(region, tariff):
    """What marks are about. EDF's two tariffs have the same free hours, in every region."""
    return region if tariff == AGILE else "EDF"


def _still_told(days):
    """Those that count whatever the region and the price: the ones that may have free hours."""
    return [day for day in days if day.endswith(" free")]


def _subscriber(row):
    endpoint, p256dh, auth, region, below, published, forecast, soon, told_until, told_days, told_soon, failing_since, tariff, told_free = row
    return Subscriber(endpoint, p256dh, auth, region, below, bool(published), bool(forecast), soon, told_until, tuple(json.loads(told_days)), told_soon, failing_since, tariff, tuple(json.loads(told_free)))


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
                self._add_columns()
                break
            except sqlite3.OperationalError:
                if time.monotonic() > until:
                    raise
                time.sleep(0.05)

    def _add_columns(self):
        """For a file from before there was a choice. A version from then can still use it afterwards."""
        with self.writing() as db:
            there = [name for _, name, *_ in db.execute("PRAGMA table_info(subscribers)")]
            for name, kind in ADDED.items():
                if name not in there:
                    db.execute(f"ALTER TABLE subscribers ADD COLUMN {name} {kind}")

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

    def put(self, endpoint, p256dh, auth, settings, shown, most=MOST):
        """Creates or replaces. Whoever is new, or asks about other prices than before, has been told of what the site shows: `shown` is `alerts.shown`."""
        region, tariff, below = asked = settings["region"], settings["tariff"], settings["below"]
        choices = [settings[name] for name in ("published", "forecast", "soon")]
        marks = shown["told_until"], json.dumps(shown["told_free"]), json.dumps(shown["told_days"])
        with self.writing() as db:
            before = db.execute("SELECT region, tariff, below, told_days FROM subscribers WHERE endpoint = ?", (endpoint,)).fetchone()
            if before is None:
                if db.execute("SELECT count(*) FROM subscribers").fetchone()[0] >= most:
                    raise Full
                db.execute(
                    "INSERT INTO subscribers (endpoint, p256dh, auth, region, tariff, below, published, forecast, soon, told_until, told_free, told_days) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (endpoint, p256dh, auth, *asked, *choices, *marks),
                )
                return
            db.execute(
                "UPDATE subscribers SET p256dh = ?, auth = ?, region = ?, tariff = ?, below = ?, published = ?, forecast = ?, soon = ? WHERE endpoint = ?",
                (p256dh, auth, *asked, *choices, endpoint),
            )
            if _prices_of(*before[:2]) != _prices_of(region, tariff):
                db.execute("UPDATE subscribers SET told_until = ?, told_free = ?, told_days = ?, told_soon = 0 WHERE endpoint = ?", (*marks, endpoint))
            elif before[:3] != asked:
                db.execute("UPDATE subscribers SET told_days = ? WHERE endpoint = ?", (json.dumps(_still_told(json.loads(before[3]))), endpoint))

    def delete(self, endpoint):
        with self.writing() as db:
            db.execute("DELETE FROM subscribers WHERE endpoint = ?", (endpoint,))

    # -------------------------------------------------------- for the sender

    def tell(self, told):
        """Keeps what subscribers were told: pairs of one as it was read, and its new marks.

        The settings may have changed since. Marks about other prices are of no use
        then, nor are days that may be below another threshold.
        """
        with self.writing() as db:
            for before, marks in told:
                asked = db.execute("SELECT region, tariff, below FROM subscribers WHERE endpoint = ?", (before.endpoint,)).fetchone()
                if asked is None or _prices_of(*asked[:2]) != _prices_of(before.region, before.tariff):
                    continue
                for name in ("told_until", "told_soon"):
                    if name in marks:
                        db.execute(f"UPDATE subscribers SET {name} = max({name}, ?) WHERE endpoint = ?", (marks[name], before.endpoint))
                if "told_free" in marks:
                    db.execute("UPDATE subscribers SET told_free = ? WHERE endpoint = ?", (json.dumps(marks["told_free"]), before.endpoint))
                if "told_days" in marks:
                    days = marks["told_days"] if asked == (before.region, before.tariff, before.below) else _still_told(marks["told_days"])
                    db.execute("UPDATE subscribers SET told_days = ? WHERE endpoint = ?", (json.dumps(days), before.endpoint))

    def worked(self, endpoint):
        with self.writing() as db:
            db.execute("UPDATE subscribers SET failing_since = NULL WHERE endpoint = ? AND failing_since IS NOT NULL", (endpoint,))

    def failed(self, endpoint, now, may_give_up=True):
        """Whether this was one failure too many, and the subscriber is gone."""
        with self.writing() as db:
            db.execute("UPDATE subscribers SET failing_since = coalesce(failing_since, ?) WHERE endpoint = ?", (now, endpoint))
            return may_give_up and db.execute("DELETE FROM subscribers WHERE endpoint = ? AND failing_since <= ?", (endpoint, now - GIVEN_UP)).rowcount > 0
