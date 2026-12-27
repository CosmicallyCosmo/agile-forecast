"""The inputs, each with the time from which anybody could have known it.

Training and testing read inputs only through `as_of`, which gives what was
public at a moment, so a later forecast or an outturn cannot leak in.
`backfill` fills this from the public archives. `predict` adds what it fetched.
"""

import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

from . import agilepredict
from .prices import LONDON

# London time, and AgilePredict's. The past is filled in as if there had been a forecast at each of these.
RUN_TIMES = ("06:15", "11:15", "16:15", "22:15")

# `known` is when a row became public and `issue` which release it belongs to. All times are UTC epoch seconds.
SCHEMA = """
CREATE TABLE IF NOT EXISTS embedded (known INTEGER, start INTEGER, solar REAL, wind REAL, PRIMARY KEY (known, start)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS near_demand (known INTEGER, start INTEGER, demand REAL, PRIMARY KEY (known, start)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS far_demand (known INTEGER, start INTEGER, demand REAL, PRIMARY KEY (known, start)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS capacity (known INTEGER, day TEXT, capacity REAL, PRIMARY KEY (known, day)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS wind (known INTEGER, start INTEGER, bm_wind REAL, PRIMARY KEY (known, start)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS margin (known INTEGER, start INTEGER, margin REAL, PRIMARY KEY (known, start)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS weather (known INTEGER, start INTEGER, fr_wind REAL, fr_rad REAL, temp_2m REAL, wind_10m REAL, rad REAL, eu_wind_cf REAL, de_sea_cf REAL, de_land_cf REAL, de_rad REAL, de_temp REAL, PRIMARY KEY (known, start)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS wind_14_days (known INTEGER, start INTEGER, bm_wind REAL, PRIMARY KEY (known, start)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS wind_day_ahead (known INTEGER, start INTEGER, bm_wind REAL, PRIMARY KEY (known, start)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS availability (fuel TEXT, day TEXT, known INTEGER, mw REAL, PRIMARY KEY (fuel, day, known)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS french_nuclear (start INTEGER PRIMARY KEY, known INTEGER, mw REAL) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS auction (start INTEGER PRIMARY KEY, price REAL) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS uncapped (start INTEGER PRIMARY KEY, price REAL) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS output (made INTEGER, start INTEGER, price REAL, PRIMARY KEY (made, start)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS shown (made INTEGER, start INTEGER, price REAL, low REAL, high REAL, PRIMARY KEY (made, start)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS runs (made INTEGER PRIMARY KEY, missing TEXT) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS gas (source TEXT, day TEXT, known INTEGER, price REAL, PRIMARY KEY (source, day, known)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS mix (start INTEGER, fuel TEXT, percent REAL, PRIMARY KEY (start, fuel)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS carbon (start INTEGER PRIMARY KEY, grams REAL, band TEXT) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS cables (start INTEGER, cable TEXT, mw REAL, PRIMARY KEY (start, cable)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS agile (start INTEGER PRIMARY KEY, without_vat REAL) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS german_residual_load (start INTEGER PRIMARY KEY, known INTEGER, mw REAL) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS continent (known INTEGER, start INTEGER, de_resid REAL, PRIMARY KEY (known, start)) WITHOUT ROWID;
"""
# The columns of each forecast's table. A file made before one was thought of gets it when opened, empty in the rows it has.
FORECASTS = {
    "embedded": ["solar", "wind"],
    "near_demand": ["demand"],
    "far_demand": ["demand"],
    "wind": ["bm_wind"],
    "margin": ["margin"],
    "weather": ["fr_wind", "fr_rad", "temp_2m", "wind_10m", "rad", "eu_wind_cf", "de_sea_cf", "de_land_cf", "de_rad", "de_temp"],
    # Nobody keeps old copies of these two. Before the first run, `wind` stands in for them.
    "wind_14_days": ["bm_wind"],
    "wind_day_ahead": ["bm_wind"],
    # What continent.py said at each run of Germany's residual load, kept as a forecast like the others.
    "continent": ["de_resid"],
}


def run_moments(day):
    return [pd.Timestamp(f"{day:%Y-%m-%d} {at}", tz=LONDON).tz_convert("UTC") for at in RUN_TIMES]


def seconds(times):
    return pd.DatetimeIndex(times).tz_convert("UTC").as_unit("s").asi8


def _series(rows):
    starts = pd.to_datetime([start for start, _ in rows], unit="s", utc=True)
    return pd.Series([price for _, price in rows], index=pd.DatetimeIndex(starts, name="start"), dtype=float)


class Archive:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=60)
        # It holds gas prices, which are not for anyone else.
        Path(path).chmod(0o600)
        self.db.executescript(SCHEMA)
        self._add_new_columns()

    def _add_new_columns(self):
        for table, columns in FORECASTS.items():
            there = {row[1] for row in self.db.execute(f"PRAGMA table_info({table})")}
            for name in columns:
                if name not in there:
                    self.db.execute(f"ALTER TABLE {table} ADD COLUMN {name} REAL")

    def close(self):
        self.db.close()

    def add_forecast(self, table, known, frame):
        """`frame` is indexed by the start of each half hour, and may have only some of the columns.

        The same release again changes no figure, and fills the gaps: the weather comes in two parts, and a column can be
        newer than a row.
        """
        known = int(pd.Timestamp(known).timestamp())
        columns = [name for name in FORECASTS[table] if name in frame]
        frame = frame[columns].dropna(how="all")
        rows = [(known, int(start), *map(float, values)) for start, values in zip(seconds(frame.index), frame.to_numpy())]
        marks = ", ".join("?" * (2 + len(columns)))
        kept = ", ".join(f"{name} = coalesce({name}, excluded.{name})" for name in columns)
        with self.db:
            # Named, as a newer version may have given the table more columns, and this one has to work with it after a step back.
            self.db.executemany(f"INSERT INTO {table} (known, start, {', '.join(columns)}) VALUES ({marks}) ON CONFLICT (known, start) DO UPDATE SET {kept}", rows)

    def add_capacity(self, known, by_day):
        """`by_day` maps a date, as text, to megawatts."""
        known = int(pd.Timestamp(known).timestamp())
        with self.db:
            self.db.executemany("INSERT OR IGNORE INTO capacity VALUES (?, ?, ?)", [(known, day, float(mw)) for day, mw in by_day.items()])

    def add_agile(self, without_vat):
        self._add_prices("agile", without_vat)

    def add_auction(self, day_ahead):
        """In GBP/MWh, by the start of each half hour."""
        self._add_prices("auction", day_ahead)

    def add_uncapped(self, day_ahead):
        """In GBP/MWh, for the half hours whose Agile price is at the cap."""
        self._add_prices("uncapped", day_ahead)

    def _add_prices(self, table, prices):
        rows = [(int(start), float(price)) for start, price in zip(seconds(prices.index), prices.to_numpy())]
        with self.db:
            self.db.executemany(f"INSERT OR REPLACE INTO {table} VALUES (?, ?)", rows)

    def add_output(self, made, day_ahead):
        """What the model said, before any correction."""
        rows = [(int(made.timestamp()), int(start), float(price)) for start, price in zip(seconds(day_ahead.index), day_ahead)]
        with self.db:
            self.db.executemany("INSERT OR REPLACE INTO output VALUES (?, ?, ?)", rows)

    def output(self, first, last):
        """What the model said in the latest run between two times, as AgilePredict has them. Empty if there was none."""
        made = self._usual_runs(first, last)[-1:]
        return _series(self.db.execute("SELECT start, price FROM output WHERE made = ? ORDER BY start", [int(moment.timestamp()) for moment in made]).fetchall() if made else [])

    def add_shown(self, made, prices):
        """What the site was given, after every correction: the day-ahead price and the sides of its band."""
        rows = [(int(made.timestamp()), int(start), *map(float, values)) for start, values in zip(seconds(prices.index), prices.to_numpy())]
        with self.db:
            self.db.executemany("INSERT OR REPLACE INTO shown VALUES (?, ?, ?, ?, ?)", rows)

    def shown_runs(self, since, until):
        """When each forecast that the site was given was made."""
        since, until = pd.Timestamp(since), pd.Timestamp(until)
        rows = self.db.execute("SELECT DISTINCT made FROM shown WHERE made BETWEEN ? AND ? ORDER BY made", (int(since.timestamp()), int(until.timestamp())))
        return [pd.Timestamp(made, unit="s", tz="UTC") for (made,) in rows]

    def shown(self, made):
        """What the site was given at `made`, by half hour."""
        rows = self.db.execute("SELECT start, price, low, high FROM shown WHERE made = ? ORDER BY start", (int(made.timestamp()),)).fetchall()
        index = pd.DatetimeIndex(pd.to_datetime([row[0] for row in rows], unit="s", utc=True), name="start")
        return pd.DataFrame([row[1:] for row in rows], index=index, columns=["day_ahead", "day_ahead_low", "day_ahead_high"])

    def add_run(self, made, missing):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO runs VALUES (?, ?)", (int(made.timestamp()), ", ".join(missing)))

    def missing_at(self, moment):
        """The inputs that the run at `moment` could not fetch. None if there was no run."""
        found = self.db.execute("SELECT missing FROM runs WHERE made = ?", (int(pd.Timestamp(moment).timestamp()),)).fetchone()
        return found and [name for name in found[0].split(", ") if name]

    def _usual_runs(self, since, until):
        """The runs that AgilePredict would have too: the first of each of its hours. It has none at 11:40, beside that of 11:15."""
        rows = self.db.execute("SELECT made FROM runs WHERE made BETWEEN ? AND ? ORDER BY made", (int(since.timestamp()), int(until.timestamp())))
        by_hour = {}
        for (made,) in rows:
            name = f"{pd.Timestamp(made, unit='s', tz='UTC').tz_convert(LONDON):%Y-%m-%d %H:%M}"
            if agilepredict.is_scheduled_forecast_name(name):
                by_hour.setdefault(name[:13], pd.Timestamp(made, unit="s", tz="UTC"))
        return list(by_hour.values())

    def last_run(self):
        """The inputs that could not be fetched. None before the first run."""
        found = self.db.execute("SELECT missing FROM runs ORDER BY made DESC LIMIT 1").fetchone()
        return found and [name for name in found[0].split(", ") if name]

    def add_availability(self, known, release):
        """`release` has a row for each `fuel` and `day`, with its `mw`."""
        known = int(pd.Timestamp(known).timestamp())
        with self.db:
            self.db.executemany(
                "INSERT OR IGNORE INTO availability VALUES (?, ?, ?, ?)", [(row.fuel, row.day, known, float(row.mw)) for row in release.itertuples()]
            )

    def availability_as_of(self, moment, fuels):
        """The latest figure public at `moment` for each day from yesterday on, summed over fuels. Days that lack one are left out."""
        moment = pd.Timestamp(moment)
        rows = self.db.execute(
            f"SELECT day, mw, max(known) FROM availability WHERE known <= ? AND day >= ? AND fuel IN ({', '.join('?' * len(fuels))}) GROUP BY fuel, day",
            (int(moment.timestamp()), f"{moment - pd.Timedelta('1D'):%Y-%m-%d}", *fuels),
        ).fetchall()
        by_day = pd.DataFrame(rows, columns=["day", "mw", "known"]).groupby("day")["mw"].agg(["sum", "count"])
        return by_day.loc[by_day["count"] == len(fuels), "sum"]

    def add_french_nuclear(self, known, mw):
        """`known` says when each figure became public. The first one kept for a time stays."""
        rows = [(int(start), int(at), float(value)) for start, at, value in zip(seconds(mw.index), seconds(known), mw)]
        with self.db:
            self.db.executemany("INSERT OR IGNORE INTO french_nuclear VALUES (?, ?, ?)", rows)

    def french_nuclear_as_of(self, moment):
        """What French reactors last made, as far as was public at `moment`. None without a figure of the last 3 days."""
        at = int(pd.Timestamp(moment).timestamp())
        found = self.db.execute("SELECT mw FROM french_nuclear WHERE known <= ? AND start > ? ORDER BY start DESC LIMIT 1", (at, at - 3 * 86400)).fetchone()
        return found and found[0]

    def add_german_residual_load(self, known, mw):
        """`known` says when each hour's figure became public. The first one kept for an hour stays, though SMARD revises them."""
        rows = [(int(start), int(at), float(value)) for start, at, value in zip(seconds(mw.index), seconds(known), mw)]
        with self.db:
            self.db.executemany("INSERT OR IGNORE INTO german_residual_load VALUES (?, ?, ?)", rows)

    def german_residual_load_as_of(self, moment):
        """Germany's residual load in MW by the hour, as far as was public at `moment`."""
        return _series(self.db.execute("SELECT start, mw FROM german_residual_load WHERE known <= ? ORDER BY start", (int(pd.Timestamp(moment).timestamp()),)).fetchall())

    def last_german_residual_load(self):
        """The start of the last hour there is a figure of. None if there is none."""
        last = self.db.execute("SELECT max(start) FROM german_residual_load").fetchone()[0]
        return None if last is None else pd.Timestamp(last, unit="s", tz="UTC")

    def add_gas(self, source, prices):
        """`prices` has the `day` that each is for, as text, when it became `known`, and the `price`. The first kept for a day and time stays."""
        rows = [(source, row.day, int(row.known.timestamp()), float(row.price)) for row in prices.itertuples()]
        with self.db:
            self.db.executemany("INSERT OR IGNORE INTO gas VALUES (?, ?, ?, ?)", rows)

    def last_gas_day(self, source):
        return self.db.execute("SELECT max(day) FROM gas WHERE source = ?", (source,)).fetchone()[0]

    def gas_as_of(self, source, moment):
        """The price of the latest day that `source` had at `moment`, and since when. None if there is none."""
        return self.db.execute("SELECT price, known FROM gas WHERE source = ? AND known <= ? ORDER BY day DESC, known DESC LIMIT 1", (source, int(pd.Timestamp(moment).timestamp()))).fetchone()

    def run_times(self, since, until):
        """When to pretend to have run, for training: at the usual times before there were runs, and then when there were."""
        real = self._usual_runs(since, until)
        before = real[0] if real else until + pd.Timedelta("1s")
        usual = [moment for day in pd.date_range(since.tz_localize(None).normalize(), before.tz_localize(None), freq="D") for moment in run_moments(day)]
        return [moment for moment in usual if since <= moment < before] + real

    def as_of(self, table, moment, max_age, having=None):
        """The latest release public at `moment`, or None if there is none that recent. `having` names a column that it must have a figure in."""
        moment = pd.Timestamp(moment)
        wanted = f" AND {having} IS NOT NULL" if having else ""
        with closing(self.db.execute(f"SELECT max(known) FROM {table} WHERE known <= ?{wanted}", (int(moment.timestamp()),))) as found:
            known = found.fetchone()[0]
        if known is None or moment.timestamp() - known > pd.Timedelta(max_age).total_seconds():
            return None
        columns = FORECASTS[table]
        rows = self.db.execute(f"SELECT start, {', '.join(columns)} FROM {table} WHERE known = ? ORDER BY start", (known,)).fetchall()
        frame = pd.DataFrame(rows, columns=["start", *columns])
        return frame.set_index(pd.DatetimeIndex(pd.to_datetime(frame.pop("start"), unit="s", utc=True), name="start"))

    def shortest_lead(self, table, moment, columns):
        """What the newest release before each half hour said of it, of those public at `moment` that have a figure in every one of `columns`."""
        full = " AND ".join(f"{name} IS NOT NULL" for name in columns)
        rows = self.db.execute(
            f"SELECT start, {', '.join(columns)}, max(known) FROM {table} WHERE known <= ? AND known <= start AND {full} GROUP BY start ORDER BY start",
            (int(pd.Timestamp(moment).timestamp()),),
        ).fetchall()
        frame = pd.DataFrame(rows, columns=["start", *columns, "known"]).drop(columns="known")
        return frame.set_index(pd.DatetimeIndex(pd.to_datetime(frame.pop("start"), unit="s", utc=True), name="start")).astype(float)

    def capacity_as_of(self, moment, max_age="10D"):
        """The latest figure public at `moment` for each day. A release leaves out the days nearest to it."""
        at = int(pd.Timestamp(moment).timestamp())
        rows = self.db.execute(
            "SELECT day, capacity, max(known) FROM capacity WHERE known <= ? AND known > ? GROUP BY day ORDER BY day",
            (at, at - int(pd.Timedelta(max_age).total_seconds())),
        ).fetchall()
        return pd.Series({day: mw for day, mw, _ in rows}, dtype=float)

    def agile(self):
        return self._prices("agile", "without_vat")

    def auction(self):
        return self._prices("auction", "price")

    def uncapped(self):
        return self._prices("uncapped", "price")

    # What powered Britain. No forecast is made from these: they are for `why`. The latest figure for a half hour takes the place of the last.

    def add_mix(self, percent):
        """Has a column for each source."""
        self._add_wide("mix", percent)

    def add_cables(self, mw):
        """Has a column for each cable."""
        self._add_wide("cables", mw)

    def _add_wide(self, table, frame):
        rows = [(int(start), name, float(value)) for name in frame for start, value in zip(seconds(frame.index), frame[name]) if pd.notna(value)]
        with self.db:
            self.db.executemany(f"INSERT OR REPLACE INTO {table} VALUES (?, ?, ?)", rows)

    def add_carbon(self, frame):
        rows = [(int(start), float(grams), band) for start, grams, band in zip(seconds(frame.index), frame["grams"], frame["band"])]
        with self.db:
            self.db.executemany("INSERT OR REPLACE INTO carbon VALUES (?, ?, ?)", rows)

    def grid_span(self, table):
        """The first and last half hour there is in `mix`, `carbon` or `cables`. None twice if it is empty."""
        found = self.db.execute(f"SELECT min(start), max(start) FROM {table}").fetchone()
        return tuple(at and pd.Timestamp(at, unit="s", tz="UTC") for at in found)

    def mix(self, since, until):
        return self._wide("mix", "fuel", "percent", since, until)

    def cables(self, since, until):
        return self._wide("cables", "cable", "mw", since, until)

    def _wide(self, table, name, value, since, until):
        """The half hours from one time up to another."""
        rows = self.db.execute(f"SELECT start, {name}, {value} FROM {table} WHERE start >= ? AND start < ?", (int(since.timestamp()), int(until.timestamp()))).fetchall()
        frame = pd.DataFrame(rows, columns=["start", "name", "value"])
        frame["start"] = pd.to_datetime(frame["start"], unit="s", utc=True)
        return frame.pivot(index="start", columns="name", values="value")

    def carbon(self, since, until):
        return _series(self.db.execute("SELECT start, grams FROM carbon WHERE start >= ? AND start < ? ORDER BY start", (int(since.timestamp()), int(until.timestamp()))).fetchall())

    def carbon_band(self, grams):
        """What NESO calls the half hour nearest to it."""
        return self.db.execute("SELECT band FROM carbon ORDER BY abs(grams - ?), start DESC LIMIT 1", (grams,)).fetchone()[0]

    def _prices(self, table, column):
        return _series(self.db.execute(f"SELECT start, {column} FROM {table} ORDER BY start").fetchall())
