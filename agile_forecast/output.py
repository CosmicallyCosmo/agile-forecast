"""Writes what the site reads: a file for each region, in the shape of AgilePredict's API, and one about their health."""

import json
import math
import os
from pathlib import Path

import pandas as pd

from .prices import REGIONS, agile_from_day_ahead

# Prices have never been outside these. Something is wrong with a forecast that is.
LOWEST, HIGHEST = -150, 100.5
FEWEST = 5 * 48


class OutputError(Exception):
    """The forecast is not fit to be shown."""


def _iso(moment):
    return pd.Timestamp(moment).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def settled_until(starts, auction):
    """The end of the last half hour of `starts` whose price is one of `auction`, or None."""
    settled = starts.intersection(auction.index)
    return _iso(settled.max() + pd.Timedelta("30min")) if len(settled) else None


def region_file(region, made, day_ahead, low, high, auction_until=None, gaps=None):
    """`auction_until` is up to when the prices are the hourly auction's own and not the model's: None if none are. `gaps` is what `run.gaps` found, or None if that is not known."""
    columns = [agile_from_day_ahead(series, region).round(2) for series in (day_ahead, low, high)]
    prices = [
        {"date_time": _iso(start), "agile_pred": middle, "agile_low": bottom, "agile_high": top}
        for start, middle, bottom, top in zip(day_ahead.index, *(column.tolist() for column in columns))
    ]
    return [{"name": f"Region | {region}", "created_at": _iso(made), "auction_until": auction_until, **({} if gaps is None else {"gaps": gaps}), "prices": prices}]


def check(files):
    if sorted(files) != sorted(REGIONS):
        raise OutputError("A region is missing")
    for region, [forecast] in files.items():
        prices = forecast["prices"]
        if len(prices) < FEWEST:
            raise OutputError(f"Region {region} has {len(prices)} half hours, fewer than {FEWEST}")
        starts = [price["date_time"] for price in prices]
        if starts != sorted(set(starts)):
            raise OutputError(f"Region {region} has half hours twice or out of order")
        for price in prices:
            low, middle, high = price["agile_low"], price["agile_pred"], price["agile_high"]
            if not all(map(math.isfinite, (low, middle, high))) or not LOWEST <= low <= middle <= high <= HIGHEST:
                raise OutputError(f"Region {region} has an impossible price at {price['date_time']}")


def write_json(path, content):
    """In one step, so that nobody reads half a file, and readable by nginx. Two processes can write the same one at once."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.{os.getpid()}.partial")
    partial.write_text(json.dumps(content, separators=(",", ":"), allow_nan=False))
    partial.chmod(0o644)
    os.replace(partial, path)


def write_forecast(folder, files):
    """All regions are checked before any is written, so a bad run leaves the last good one."""
    check(files)
    for region, content in files.items():
        write_json(Path(folder) / "forecast" / f"{region}.json", content)
