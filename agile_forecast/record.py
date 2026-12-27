"""The record of the forecast: what it said of each day in the days before, beside what the day then cost.

The site's page about how good the forecast has been reads a file for each
month, `record/2026-12.json`. Prices are the day-ahead ones behind Agile's, in
GBP/MWh, so one file does for all regions: the site has the formula.

    {"version": 1, "days": {"2026-12-26": {"real": [...], "ahead": {"1": {"made": 1766..., "price": [...], "low": [...], "high": [...]}}}}}

`ahead` is by how many days before it the forecast was made. Of a day's
forecasts the last before the hourly auction counts, which is that of 11:15:
after the auction, the next day's prices are known and not predicted.
"""

import json
from pathlib import Path

import pandas as pd

from . import model, output
from .prices import LONDON

AHEAD = range(1, 7)
VERSION = 1


def half_hours(day):
    """Those of a day in London: 46 or 50 when the clocks change."""
    start = pd.Timestamp(f"{day:%Y-%m-%d}", tz=LONDON)
    return pd.date_range(start, start + pd.DateOffset(days=1), freq="30min", inclusive="left").tz_convert("UTC")


def counts_until(day):
    """When the hourly auction's prices for the day after come out."""
    return pd.Timestamp(f"{day:%Y-%m-%d} 11:30", tz="UTC")


def counted(moments):
    """Of some runs, the one of each day in London that the record goes by."""
    by_day = {}
    for made in sorted(moments):
        day = made.tz_convert(LONDON).tz_localize(None).normalize()
        if made < counts_until(day):
            by_day[day] = made
    return by_day


def knows_tomorrow(now, agile, auction):
    """Whether prices of the next day in London were out already, so that its forecast would be judged on what it was told. The auction's can be early."""
    tomorrow = pd.Timestamp(f"{now.tz_convert(LONDON) + pd.Timedelta('1D'):%Y-%m-%d}", tz=LONDON)
    return any(len(prices) > 0 and prices.index[-1] >= tomorrow for prices in (agile, auction))


def entry(day, real, forecasts):
    """What the file has of a day, or None before all its prices are out. `forecasts` maps the day each was made on to when, and to its prices.

    A day that nothing was forecast of has its prices alone: the site needs them as a simple guess of the days after it.
    """
    index = half_hours(day)
    prices = real.reindex(index)
    if prices.isna().any():
        return None
    ahead = {}
    for days in AHEAD:
        made, said = forecasts.get(day - pd.Timedelta(days=days), (None, None))
        said = None if said is None else said.reindex(index)
        if said is None or said.isna().any(axis=None):
            continue
        columns = [said[name] for name in model.PRICES]
        ahead[str(days)] = {"made": int(made.timestamp())} | {
            name: column.round(1).tolist() if name == "price" else column.round().astype(int).tolist() for name, column in zip(("price", "low", "high"), columns)
        }
    return {"real": prices.round(1).tolist(), "ahead": ahead}


def write(folder, real, forecasts, since, until):
    """A file for each month that has a day between two. Other days of those months that are there already stay, and so do forecasts that are not in `forecasts`."""
    months = {}
    for day in pd.date_range(since, until, freq="D"):
        found = entry(day, real, forecasts)
        if found:
            months.setdefault(f"{day:%Y-%m}", {})[f"{day:%Y-%m-%d}"] = found
    for month, days in months.items():
        path = Path(folder) / f"{month}.json"
        before = json.loads(path.read_text())["days"] if path.exists() else {}
        for day, found in days.items():
            found["ahead"] = dict(sorted((before.get(day, found)["ahead"] | found["ahead"]).items()))
        output.write_json(path, {"version": VERSION, "days": dict(sorted((before | days).items()))})


def update(archive, folder, now):
    """Adds the days whose prices have come out since. The forecasts are those that the site was given: none is ever made again."""
    today = now.tz_convert(LONDON).tz_localize(None).normalize()
    since = today - pd.Timedelta("7D")
    runs = counted(archive.shown_runs(since - pd.Timedelta(days=AHEAD[-1]), now))
    forecasts = {day: (made, archive.shown(made)) for day, made in runs.items()}
    write(Path(folder) / "record", model.day_ahead(archive), forecasts, since, today + pd.Timedelta("1D"))
