"""`why`: what moved each day's price away from the usual, for the site's page about that.

A file for each day, `why/2026-12-26.json`, and `why/days.json`, which says
from which day to which there are any, and which of those between have none. Prices are the day-ahead ones behind
Agile's, in GBP/MWh, so one file does for all regions: the site has the formula.

    {"version": 1, "day": "2026-12-26", "made": 1798..., "usualDays": 28, "gas": "cheaper",
     "record": {"start": "2026-12-03T17:00Z", "wholesale": 643.96}, "dear": [["2026-12-03T17:00Z", 643.96], ...],
     "mix": {"now": {...}, "then": {...}}, "carbon": {...}, "neighbours": {...},
     "slots": [{"start": "2026-12-26T00:00Z", "wholesale": 64.9, "usual": 142.6, "reasons": {...}, "now": {...}, "then": {...}}, ...]}

`now` is the day and `then` the days before it. The reasons are shares of the
gap between the two (Shapley values) by a model that may move the price only the
sensible way: more wind never makes it dearer. It learns only from the days
before the one it explains, and from what was forecast before each auction. So
a day's reasons do not change, but for the last hour's, whose price is late.

The mix of the grid, its carbon and the cables do: until the day is over some of
them are NESO's forecast or missing. `made` is when they were fetched, and a day
is done when that is a few hours after its end.

The price of gas is never in a file: no licence was found for showing it. Only
which way it went is.
"""

import itertools
import json
import logging
import math
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import model, run, sources
from .output import write_json
from .prices import LONDON
from .record import counts_until, half_hours

log = logging.getLogger(__name__)

VERSION = 1
# The days that make up the usual one.
USUAL_DAYS = 28
# Which input each reason is. The time is one too, but both days have the same.
REASONS = {"wind": "wind", "sun": "solar", "demand": "use", "gas": "gas_ttf", "abroad": "eu_wind_cf"}
FEATURES = [*REASONS.values(), "time"]
# What these are made from.
NEEDED = ["bm_wind", "emb_wind", "solar", "demand", "nuclear", "gas_ttf", "eu_wind_cf"]
# Which way more of each may move the price.
SIGNS = [-1, -1, 1, 1, -1, 0]
# With fewer days than this to learn from, there are no reasons.
FEWEST_DAYS = 60
# A change of gas under this is called none.
GAS_SAME = 0.03
# In no region does the ceiling hold a wholesale price under this: 36.07p, in region P from 4pm to 7pm.
DEAR = 360
# Tomorrow's prices end an hour before its midnight.
LATE = 2
# After the end of a day, until its measured figures are all in.
SETTLED = pd.Timedelta("6h")
# How many days before today are looked at again, if theirs are not done.
LOOK_BACK = 7

# The parts of a file that `explain` makes.
KEPT = ("usualDays", "gas", "record", "dear", "slots")

CABLES = {
    "France": ("INTFR", "INTIFA2", "INTELEC"),
    "Netherlands": ("INTNED",),
    "Belgium": ("INTNEM",),
    "Denmark": ("INTVKL",),
    "Norway": ("INTNSL",),
    "Ireland": ("INTIRL", "INTEW", "INTGRNL"),
}


# ------------------------------------------------------------ the reasons


def _auctioned(archive, day):
    """What was forecast for the prices that were set the day before `day`: they are for 24 hours from 23:00. None if nothing was."""
    frame = model.inputs(archive, counts_until(day - pd.Timedelta("1D")), missing=[], late=pd.Timedelta(0))
    if frame is None:
        return None
    index = half_hours(day)
    return frame.reindex(index[:-2].union(index[:2] - pd.Timedelta("1h")))


def _is_known(archive, day, count):
    """Whether all that the first `count` half hours of a day are explained by was forecast. That is quick to find out, and `table` is not."""
    found = [frame for each in (day, day + pd.Timedelta("1D")) if (frame := _auctioned(archive, each)) is not None]
    return bool(found) and bool(pd.concat(found).reindex(half_hours(day)[:count])[NEEDED].notna().all(axis=None))


def table(archive, until):
    """The inputs and the price of every half hour in the archive, up to the end of a day."""
    prices = model.day_ahead(archive)
    # Inputs are kept from the archive's first day on, so there are none from before the auction for that one.
    first = prices.index[0].tz_convert(LONDON).tz_localize(None).normalize() + pd.Timedelta("1D")
    found = [frame for day in pd.date_range(first, until + pd.Timedelta("1D"), freq="D") if (frame := _auctioned(archive, day)) is not None]
    if not found:
        return None
    rows = pd.concat(found)
    local = rows.index.tz_convert(LONDON)
    rows["price"] = prices.reindex(rows.index)
    rows["wind"] = rows["bm_wind"] + rows["emb_wind"]
    # Of the grid's demand, small wind and solar farms have taken their part off already.
    rows["use"] = rows["demand"] + rows["emb_wind"] + rows["solar"]
    rows["time"] = local.hour + local.minute / 60
    rows["day"] = local.strftime("%Y-%m-%d")
    return rows.dropna(subset=["price", "nuclear", *FEATURES])


def _fit(rows):
    trees = lgb.LGBMRegressor(
        n_estimators=250, learning_rate=0.05, num_leaves=15, min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        verbose=-1, n_jobs=1, random_state=1, monotone_constraints=SIGNS,
    )  # fmt: skip
    return trees.fit(rows[FEATURES], rows["price"])


def _shares(trees, now, then):
    """How much each reason moves the price from each row of `then` to that of `now`: its mean effect over every order of changing them."""
    count = len(REASONS)
    said = {}
    for size in range(count + 1):
        for changed in itertools.combinations(range(count), size):
            mixed = then.copy()
            mixed[:, changed] = now[:, changed]
            said[changed] = trees.predict(pd.DataFrame(mixed, columns=FEATURES))
    shares = {}
    for i, name in enumerate(REASONS):
        shares[name] = np.zeros(len(then))
        others = [j for j in range(count) if j != i]
        for size in range(count):
            weight = math.factorial(size) * math.factorial(count - size - 1) / math.factorial(count)
            for changed in itertools.combinations(others, size):
                shares[name] += weight * (said[tuple(sorted((*changed, i)))] - said[changed])
    return shares


def _stamp(moment):
    return moment.strftime("%Y-%m-%dT%H:%MZ")


def _power(row):
    gigawatts = lambda name: round(float(row[name]) / 1000, 1)
    return {"wind": gigawatts("wind"), "sun": gigawatts("solar"), "nuclear": gigawatts("nuclear"), "demand": gigawatts("use"), "abroad": round(float(row["eu_wind_cf"]) * 100, 1)}


def _usual_prices(prices, day):
    """The prices of the days before, with their `day` and `time`. All of them count, also those of a day whose inputs are not known."""
    first = half_hours(day - pd.Timedelta(days=USUAL_DAYS))[0]
    price = prices[(prices.index >= first) & (prices.index < half_hours(day)[0])].dropna()
    local = price.index.tz_convert(LONDON)
    # When the clocks go back an hour comes twice, and one of each counts.
    return pd.DataFrame({"price": price, "day": local.strftime("%Y-%m-%d"), "time": local.hour + local.minute / 60}).drop_duplicates(["day", "time"])


def explain(rows, prices, day, count):
    """The part of a day's file that its price is explained by, for its first `count` half hours. None if something of them is not known."""
    name = f"{day:%Y-%m-%d}"
    before = rows[rows["day"] < name]
    now = rows[rows["day"] == name]
    if len(now) != count or not now.index.equals(half_hours(day)[:count]) or before["day"].nunique() < FEWEST_DAYS:
        return None
    paid = _usual_prices(prices, day)
    usual = before[before["day"] >= f"{day - pd.Timedelta(days=USUAL_DAYS):%Y-%m-%d}"].drop_duplicates(["day", "time"])
    pairs = now.reset_index()[["time"]].reset_index(names="row").merge(usual.reset_index(names="start"), on="time").sort_values(["row", "start"])
    if set(pairs["row"]) != set(range(count)):
        return None
    shares = _shares(_fit(before), now[FEATURES].to_numpy()[pairs["row"]], pairs[FEATURES].to_numpy())
    shares = pd.DataFrame(shares).groupby(pairs["row"].to_numpy()).mean()
    then = pairs.drop(columns=["start", "day", "price"]).groupby("row").mean()
    then["price"] = paid.groupby("time")["price"].mean().reindex(now["time"]).to_numpy()
    slots = []
    for i, (start, row) in enumerate(now.iterrows()):
        reasons = {reason: round(float(shares.loc[i, reason]), 1) for reason in REASONS}
        slots.append({
            "start": _stamp(start), "wholesale": round(float(row["price"]), 2), "usual": round(float(then.loc[i, "price"]), 2),
            "reasons": reasons, "now": _power(row), "then": _power(then.loc[i]),
        })  # fmt: skip
    dearest = paid["price"].idxmax()
    gas = now["gas_ttf"].mean() / usual["gas_ttf"].mean() - 1
    return {
        "usualDays": int(paid["day"].nunique()),
        "gas": "same" if abs(gas) <= GAS_SAME else "cheaper" if gas < 0 else "dearer",
        "record": {"start": _stamp(dearest), "wholesale": round(float(paid["price"].max()), 2)},
        "dear": [[_stamp(start), round(float(price), 2)] for start, price in paid.loc[paid["price"] > DEAR, "price"].sort_index().items()],
        "slots": slots,
    }


# ------------------------------------------------------------ the grid


def _spans(since, until, longest):
    while since < until:
        yield since, min(since + longest, until)
        since += longest


def fetch_grid(archive, needed, unfinished, now):
    """Brings the mix, the carbon and the cables up to date, and gives the names of what failed.

    `needed` is where the usual days begin, for an archive that has none of them, and `unfinished` the first day whose figures may still change.
    """
    tomorrow = half_hours(now.tz_convert(LONDON).tz_localize(None).normalize() + pd.Timedelta("1D"))[-1] + model.HALF_HOUR
    # The most that each answers at once is 14 days and 7.
    parts = {
        "mix": (sources.grid_mix, archive.add_mix, pd.Timedelta("13D"), tomorrow),
        "carbon": (sources.grid_carbon, archive.add_carbon, pd.Timedelta("13D"), tomorrow),
        "cables": (sources.cables, archive.add_cables, pd.Timedelta("6D"), now),
    }
    failed = []
    for name, (ask, keep, longest, until) in parts.items():
        first, last = archive.grid_span(name)
        # A source can lack the first of them for good, so a day less will do.
        since = needed if first is None or first > needed + pd.Timedelta("1D") else min(unfinished, last)
        try:
            for begin, end in _spans(since, until, longest):
                keep(ask(begin, end))
        except (sources.SourceError, LookupError, TypeError, ValueError) as error:
            log.warning("without the grid's %s: %s", name, error)
            failed.append(name)
    return failed


def grid(archive, day):
    """What powered Britain, how clean it was and what the cables carried, on a day and on those before. None for what is not known of the day."""
    index = half_hours(day)
    first = half_hours(day - pd.Timedelta(days=USUAL_DAYS))[0]
    last = index[-1] + model.HALF_HOUR
    split = lambda frame: (frame[frame.index >= index[0]], frame[frame.index < index[0]])
    # NESO has gaps, such as 20 and 21 December 2026. The mean of part of a day would not do for all of it.
    whole = lambda now, then: len(now) >= len(index) - LATE and len(then) > 0
    rounded = lambda frame: {name: round(float(value), 1) for name, value in frame.mean().items()}

    mix_now, mix_then = split(archive.mix(first, last))
    carbon_now, carbon_then = split(archive.carbon(first, last))
    cables_now, cables_then = split(archive.cables(first, last))

    def grams(series):
        mean = round(float(series.mean()))
        return {"grams": mean, "index": archive.carbon_band(mean)}

    def flows(frame):
        mean = frame.mean()
        return {country: round(float(sum(mean.get(cable, 0) for cable in cables)) / 1000, 1) for country, cables in CABLES.items()}

    return {
        "mix": {"now": rounded(mix_now), "then": rounded(mix_then)} if whole(mix_now, mix_then) else None,
        "carbon": {"now": grams(carbon_now), "then": grams(carbon_then)} if whole(carbon_now, carbon_then) else None,
        "neighbours": {"now": flows(cables_now), "then": flows(cables_then)} if len(cables_now) and len(cables_then) else None,
    }


# ------------------------------------------------------------ the files


def _read(path):
    """The file of a day, or None if there is none of this version."""
    try:
        file = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return file if file.get("version") == VERSION else None


def _end(day):
    return half_hours(day)[-1] + model.HALF_HOUR


def _done(file, day):
    return file is not None and len(file["slots"]) == len(half_hours(day)) and file["made"] >= (_end(day) + SETTLED).timestamp()


def _priced(prices, day):
    """How many half hours of a day have a price, from its midnight on without a gap. 0 if more than the last hour is missing."""
    known = prices.reindex(half_hours(day)).notna().to_numpy()
    count = len(known) if known.all() else int(known.argmin())
    return count if count >= len(known) - LATE else 0


def last_made(folder, now):
    """When the grid's figures of the newest file were fetched, for `health`. There has to be a file of today."""
    folder = Path(folder) / "why"
    today = f"{now.tz_convert(LONDON):%Y-%m-%d}"
    if not (folder / f"{today}.json").exists():
        raise ValueError(f"there are no reasons for {today}")
    newest = json.loads((folder / "days.json").read_text())["last"]
    return pd.Timestamp(json.loads((folder / f"{newest}.json").read_text())["made"], unit="s", tz="UTC")


def write_why(archive, folder, now=None, since=None):
    """Writes the files of the days whose prices are out and that are not done, from `since` or a week ago up to tomorrow."""
    now = now or pd.Timestamp.now(tz="UTC").floor("s")
    folder = Path(folder) / "why"
    today = now.tz_convert(LONDON).tz_localize(None).normalize()
    tomorrow = today + pd.Timedelta("1D")
    prices = model.day_ahead(archive)
    if now >= model.price_out(half_hours(tomorrow)[:1])[0] and not _priced(prices, tomorrow):
        # `update` runs too seldom to have them soon after they are out.
        try:
            run.fetch_agile(archive, now)
            prices = model.day_ahead(archive)
        except (sources.SourceError, LookupError, TypeError, ValueError) as error:
            log.warning("without new prices: %s", error)

    first = pd.Timestamp(since) if since is not None else today - pd.Timedelta(days=LOOK_BACK)
    files = {day: _read(folder / f"{day:%Y-%m-%d}.json") for day in pd.date_range(first, tomorrow, freq="D")}
    todo = {day: file for day, file in files.items() if _priced(prices, day) and not _done(file, day)}
    if todo:
        failed = fetch_grid(archive, half_hours(min(todo) - pd.Timedelta(days=USUAL_DAYS))[0], half_hours(min(todo))[0], now)
    rows = None
    written = []
    for day, before in todo.items():
        count = _priced(prices, day)
        if before and len(before["slots"]) == count:
            reasons = {name: before[name] for name in KEPT}
        else:
            reasons = None
            if _is_known(archive, day, count):
                rows = table(archive, max(todo)) if rows is None else rows
                reasons = explain(rows, prices, day, count)
            if reasons is None:
                log.warning("no reasons for %s, as some of what was forecast for it is not known", f"{day:%Y-%m-%d} from {_stamp(half_hours(day)[len(before['slots']) if before else 0])}")
                if before is None:
                    continue
                # Then those of its other half hours stay, and only the grid's figures are new.
                reasons = {name: before[name] for name in KEPT}
        # Figures that could not be had again are as old as they were.
        made = before["made"] if failed and before else int(now.timestamp())
        write_json(folder / f"{day:%Y-%m-%d}.json", {"version": VERSION, "day": f"{day:%Y-%m-%d}", "made": made, **reasons, **grid(archive, day)})
        written.append(day)
    days = sorted(path.stem for path in folder.glob("20*.json"))
    if days:
        missing = sorted({f"{day:%Y-%m-%d}" for day in pd.date_range(days[0], days[-1], freq="D")} - set(days))
        write_json(folder / "days.json", {"version": VERSION, "first": days[0], "last": days[-1], "missing": missing})
    log.info("wrote the reasons for %d days, up to %s", len(written), days[-1] if days else "none")
