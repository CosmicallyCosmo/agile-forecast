"""`backtest-free-hours`: how the chance of free hours would have done on a long stretch of the past, for the site to show.

Nobody was told these chances. Each is what the model of now would have said
that morning, from only what was public, by weights learnt again at the start
of each month from only what was known by then.

    {"version": 1, "days": [{"day": "2026-02-01", "free": [[1766..., 1766...]], "given": null, "chance": {"1": 0.41, "2": 0.3}}]}

The oldest day is first. `free` and `chance` are as in `past` of free-hours.json:
`free` is by today's formula, also for days before it. `given` is when EDF
charged nothing, also if it was for another reason than a low price. It is null
for a day without a price of EDF's for each half hour.
"""

import json
import logging
from pathlib import Path

import pandas as pd

from . import free_hours, model, output, record
from .free_hours import AHEAD, DAY, FEWEST_DAYS

log = logging.getLogger(__name__)
VERSION = 1


def walk(archive, since, learn_since, until, holidays):
    """What each morning would have said of the days from `since` on that are settled at `until`. The day chances, by run and day."""
    first = (since - AHEAD[-1] * DAY).tz_localize("UTC")
    if first - learn_since < FEWEST_DAYS * DAY:
        raise ValueError(f"The first weights would be learnt from {(first - learn_since).days} days. It takes {FEWEST_DAYS}")
    runs = record.counted(archive.run_times(learn_since, until - pd.Timedelta("1s"))).values()
    table = free_hours.examples(archive, runs, holidays, until)
    out = model.auction_out(table.index)
    said = []
    starts = [first, *pd.date_range(first, until, freq="MS", inclusive="right")]
    for start, end in zip(starts, [*starts[1:], until]):
        frame = table[(table["made"] >= start) & (table["made"] < end)]
        if len(frame):
            # What free_hours.examples would give at `start`.
            fitted = free_hours.fit(table[(table["made"] < start) & (out <= start)], start)
            said.append(free_hours.chances(fitted, frame)[1])
            log.info("weights of %s, learnt from %d mornings and %d free days", f"{start:%Y-%m-%d}", fitted["runs"], fitted["free_days"])
    return pd.concat(said)


def given(prices, day):
    """When EDF charged nothing on a day of its, or None if a half hour has no price."""
    index = free_hours.hours(day)
    halves = [prices.reindex(index + pd.Timedelta(minutes=minutes)) for minutes in (0, 30)]
    if any(half.isna().any() for half in halves):
        return None
    return free_hours.spells(pd.Series((halves[0].to_numpy() <= 0) & (halves[1].to_numpy() <= 0), index=index))


def entries(archive, chances, since, until, prices):
    """One for each settled day from `since` on that a chance was given of."""
    auction = free_hours.known_auction(archive, until, past=True)
    ahead = {}
    for (made, day), chance in chances.items():
        ahead.setdefault(day, {})[(day - free_hours.today(made)).days] = round(float(chance), 2)
    found = []
    for day in pd.date_range(since, free_hours.edf_day(auction.index[-1:])[0], freq="D"):
        free = free_hours.free_hours(auction, day)
        if free is not None and day in ahead:
            chance = {str(days): said for days, said in sorted(ahead[day].items())}
            found.append({"day": f"{day:%Y-%m-%d}", "free": free_hours.spells(free), "given": given(prices, day), "chance": chance})
    return found


def read_prices(path):
    """EDF's, from a file that has the price of each half hour in pence by its start: {"2026-04-02T00:00:00+00:00": 12.3}."""
    prices = json.loads(Path(path).read_text()) if path else {}
    return pd.Series(list(prices.values()), index=pd.to_datetime(list(prices), utc=True), dtype=float)


def write(archive, path, since, learn_since, until, holidays, edf=None):
    chances = walk(archive, since, learn_since, until, holidays)
    days = entries(archive, chances, since, until, read_prices(edf))
    output.write_json(path, {"version": VERSION, "days": days})
    log.info("%d days, %d of them free, to %s", len(days), sum(bool(entry["free"]) for entry in days), days[-1]["day"])
