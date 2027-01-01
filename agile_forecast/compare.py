"""Keeps AgilePredict's forecasts beside ours and the real prices, for one region.

A private benchmark only. AgilePredict offers its forecasts for private,
non-commercial use, so what this keeps has a file of its own in a folder that
nginx does not serve. It is never shown, and never used to train or adjust the
model. Besides this, only summary.py reads it, for an email to whoever runs the
server. `log` asks AgilePredict once.
"""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

from . import metrics, sources
from .archive import seconds
from .model import price_out

THEIRS = "https://agilepredict.com/api/{region}"
REGION = "A"
SCHEMA = """
CREATE TABLE IF NOT EXISTS forecast (logged INTEGER, who TEXT, made INTEGER, start INTEGER, price REAL, low REAL, high REAL, PRIMARY KEY (logged, who, start)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS actual (start INTEGER PRIMARY KEY, price REAL) WITHOUT ROWID;
"""


def open_log(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.executescript(SCHEMA)
    return db


def add_forecast(db, logged, who, answer):
    """`answer` is in the shape of AgilePredict's API, which our files have too."""
    try:
        made = int(pd.Timestamp(answer[0]["created_at"]).timestamp())
        rows = [
            (logged, who, made, int(pd.Timestamp(row["date_time"]).timestamp()), row["agile_pred"], row["agile_low"], row["agile_high"])
            for row in answer[0]["prices"]
        ]
    except (LookupError, TypeError, ValueError) as error:
        raise sources.SourceError(f"The forecast of {who} has an unexpected shape") from error
    db.executemany("INSERT OR IGNORE INTO forecast VALUES (?, ?, ?, ?, ?, ?, ?)", rows)


def log(path, ours, region=REGION, now=None):
    now = now or pd.Timestamp.now(tz="UTC").floor("s")
    with closing(open_log(path)) as db:
        # First and by themselves, so that the real prices are kept whoever else is down.
        rates = sources.agile_rates(sources.agile_product(), region, now - pd.Timedelta("9D"), now + pd.Timedelta("2D"))
        with db:
            db.executemany("INSERT OR REPLACE INTO actual VALUES (?, ?)", list(zip(seconds(rates.index).tolist(), rates["value_inc_vat"].tolist())))
        theirs = sources.get_json(THEIRS.format(region=region), {"days": 7, "forecast_count": 1, "high_low": "true"}, tries=1)
        # Both or neither, so that every entry can be compared.
        with db:
            add_forecast(db, int(now.timestamp()), "ours", json.loads(Path(ours).read_text()))
            add_forecast(db, int(now.timestamp()), "AgilePredict", theirs)


def joined(path):
    """The half hours both had, whose price was not out when either was made and is now."""
    with closing(open_log(path)) as db:
        forecasts = pd.read_sql_query("SELECT * FROM forecast", db)
        actual = pd.read_sql_query("SELECT * FROM actual", db)
    sides = [
        forecasts[forecasts["who"] == who].drop(columns="who").rename(columns={"price": who, "low": f"{who}_low", "high": f"{who}_high", "made": f"{who}_made"})
        for who in ("ours", "AgilePredict")
    ]
    table = sides[0].merge(sides[1], on=["logged", "start"]).merge(actual.rename(columns={"price": "actual"}), on="start")
    # The same pair logged twice counts once.
    table = table.drop_duplicates(["ours_made", "AgilePredict_made", "start"])
    last_week = actual.assign(start=actual["start"] + 7 * 86400).rename(columns={"price": "last week"})
    table = table.merge(last_week, on="start", how="inner")
    newer = pd.to_datetime(table[["ours_made", "AgilePredict_made"]].max(axis=1), unit="s", utc=True)
    table["start"] = pd.to_datetime(table["start"], unit="s", utc=True)
    table["hours_ahead"] = (table["start"] - newer).dt.total_seconds() / 3600
    table["run"] = table["logged"]
    starts, newer = pd.DatetimeIndex(table["start"]), pd.DatetimeIndex(newer)
    # Nord Pool gives out the hourly auction's prices at about 10:00 in London the day before. Both pass them on.
    table["settled"] = price_out(starts) - pd.Timedelta("6h") <= newer
    return table[(price_out(starts) > newer) & (table["hours_ahead"] >= 0)]


def report(path):
    table = joined(path)
    if table.empty:
        return "Nothing to compare yet. Real prices have to come out first."
    names = ["ours", "AgilePredict", "last week"]
    parts = (("What the models predicted:", table[~table["settled"]]), ("What the hourly auction had settled, which both pass on:", table[table["settled"]]))
    return "\n\n".join(f"{title}\n{metrics.summary(part, names)}" for title, part in parts if len(part))
