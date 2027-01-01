"""The chance of free electricity on EDF's FreePhase Dynamic tariff in the next days, and which hours are free once that is settled.

EDF's day runs from 23:00 to 23:00 in London and has three bands: green from
23:00 to 6:00, red from 16:00 to 19:00, and amber for the rest. Its prices
follow Nord Pool's hourly auction, which NESO has the day before. A whole band
is free when the formula gives 0p or less for its mean price. In another one,
an hour is free if its own price is 0 or less. Red hours never are, and what
EDF gives away on top, as when football is on, is not forecast.

The site reads `forecast/free-hours.json`:

    {"version": 1, "made": 1766..., "days": [
        {"day": "2026-12-29", "settled": true, "chance": null, "hours": null, "free": [[1766..., 1766...]]},
        {"day": "2026-12-30", "settled": false, "chance": 0.12, "hours": [{"start": 1766..., "chance": 0.03}, ...], "free": null}],
     "past": [{"day": "2026-12-27", "free": [], "chance": {"1": 0.41, "2": 0.3}, "replayed": true}]}

The chances come from two logistic regressions, one for an hour and one for a
day. Their weights are in free_hours.json. No update learns them again: they
need more than a year of the past, which a server need not have, and in the
tests weights up to 9 months old did as well as new ones. `fit-free-hours` learns new ones.
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import model, output, record
from .prices import LONDON

log = logging.getLogger(__name__)
VERSION = 1
NAME = "free-hours.json"
FITS = Path(__file__).with_name("free_hours.json")
HOUR, DAY = pd.Timedelta("1h"), pd.Timedelta("1D")
# EDF's formula for a band in p/kWh, before VAT, from the mean price of the auction there. In region H, but all are free at the same times.
# It is that of 1 April 2026 on, for the past as well: what is asked is whether such a day would be free now. EDF changes it each April.
MULTIPLIER, SHIFT = 2.08, -3.34
AHEAD = record.AHEAD
# How many settled days the file has.
PAST = 90
# How old a weather forecast may be, if this run got none.
WEATHER_USABLE = "12h"
# How long ago the last known price may have run out. The "last week" that the chances go by ends there.
AUCTION_USABLE = pd.Timedelta("3D")
# What the chance of an hour goes by. `price_` is what the last week cost, and `band_` a mean over the hour's band.
INPUTS = ("demand", "eu_wind_cf", "emb_wind", "solar", "price_week", "price_hour", "band_demand", "band_eu_wind_cf", "band_emb_wind", "day_off", "ahead", "amber")
DAY_INPUTS = ("likeliest", "mean", "ahead")
# As much of the past as there has to be to learn from.
FEWEST_DAYS = 365


# ------------------------------------------------------------ what is free


def edf_day(starts):
    """The day of EDF's that each time is in, by its date. It begins at 23:00 the evening before."""
    return (starts.tz_convert(LONDON).tz_localize(None) + HOUR).normalize()


def hours(day):
    """Those of a day of EDF's: 23 or 25 when the clocks change."""
    first, end = (pd.Timestamp(f"{date:%Y-%m-%d} 23:00", tz=LONDON) for date in (day - DAY, day))
    return pd.date_range(first, end, freq="1h", inclusive="left", name="start").tz_convert("UTC")


def bands(starts):
    hour = starts.tz_convert(LONDON).hour
    return np.select([(hour >= 23) | (hour < 6), (hour >= 16) & (hour < 19)], ["green", "red"], "amber")


def free_hours(auction, day):
    """Whether each hour of a day of EDF's is free, or None before the auction's prices are out for all of it. `auction` is in GBP/MWh."""
    index = hours(day)
    price = auction.reindex(index) / 10
    if price.isna().any():
        return None
    band = bands(index)
    whole = MULTIPLIER * price.groupby(band).transform("mean") + SHIFT <= 0
    return (whole | (price <= 0)) & (band != "red")


def spells(free):
    """From when until when, in epoch seconds. Hours in a row are one spell."""
    found = []
    for start in (int(at.timestamp()) for at in free.index[free]):
        if found and found[-1][1] == start:
            found[-1][1] = start + 3600
        else:
            found.append([start, start + 3600])
    return found


# ------------------------------------------------------------ the inputs


def known_auction(archive, now, past=False):
    """`past` leaves out what was not out yet at `now`."""
    auction = archive.auction()
    return auction[model.auction_out(auction.index) <= now] if past else auction


def inputs(archive, now, auction, holidays):
    """INPUTS for each hour of the next six days, red ones too, as they were known at `now`. Days that lack one for any hour are left out.

    `auction` has the prices that were out. A forecast of up to WEATHER_USABLE ago stands in for one that could not be fetched.
    """
    frame = model.inputs(archive, now, missing=[], late=pd.Timedelta(0))
    weather = archive.as_of("weather", now, WEATHER_USABLE, having="eu_wind_cf")
    if frame is None or weather is None or auction.empty or auction.index[-1] < now - AUCTION_USABLE:
        return pd.DataFrame(columns=["day", "band", *INPUTS])
    frame["eu_wind_cf"] = weather["eu_wind_cf"].reindex(frame.index)
    frame = frame[["demand", "eu_wind_cf", "emb_wind", "solar"]].astype(float)
    frame = frame.groupby(frame.index.floor("1h")).mean().rename_axis("start")

    week = auction[(auction.index > auction.index[-1] - 7 * DAY) & (auction.index.minute == 0)]
    frame["price_week"] = week.mean()
    frame["price_hour"] = week.groupby(week.index.tz_convert(LONDON).hour).mean().reindex(frame.index.tz_convert(LONDON).hour).to_numpy()

    frame["day"], frame["band"] = edf_day(frame.index), bands(frame.index)
    for name in ("demand", "eu_wind_cf", "emb_wind"):
        frame[f"band_{name}"] = frame.groupby(["day", "band"])[name].transform("mean")
    frame["day_off"] = (frame["day"].dt.day_of_week >= 5) | frame["day"].dt.strftime("%Y-%m-%d").isin(holidays)
    frame["ahead"] = (frame["day"] - today(now)).dt.days
    frame["amber"] = frame["band"] == "amber"
    frame = frame[frame["ahead"].isin(AHEAD)].astype({name: float for name in INPUTS})
    whole = frame.dropna(subset=list(INPUTS)).groupby("day").size()
    return frame[frame["day"].isin([day for day, count in whole.items() if count == len(hours(day))])]


def today(now):
    return now.tz_convert(LONDON).tz_localize(None).normalize()


# ------------------------------------------------------------ the chances


def _logit(chance):
    chance = np.clip(chance, 1e-6, 1 - 1e-6)
    return np.log(chance / (1 - chance))


def _chance(weights, frame):
    return 1 / (1 + np.exp(-(weights["intercept"] + sum(weight * frame[name] for name, weight in weights["weights"].items()))))


def _by_day(frame, chance):
    """DAY_INPUTS for each day of each run in `frame`, from the chance of each of its hours."""
    days = frame.assign(chance=chance).groupby([name for name in ("made", "day") if name in frame])
    return pd.DataFrame({"likeliest": _logit(days["chance"].max()), "mean": _logit(days["chance"].mean()), "ahead": days["ahead"].first()})


def chances(fitted, frame):
    """The chance that each hour is free, without red ones, and that any hour of each day is.

    That of a day is not worked out from those of its hours as if they were independent: it is learnt, but is at least that of
    its likeliest hour. In practice it is mostly that.
    """
    frame = frame[frame["band"] != "red"]
    by_hour = _chance(fitted["hour"], frame)
    days = _by_day(frame, by_hour)
    likeliest = 1 / (1 + np.exp(-days["likeliest"]))
    return by_hour, np.maximum(_chance(fitted["day"], days), likeliest)


def fits():
    """The weights, the oldest first. Each has the time `until` which it knew what happened."""
    return json.loads(FITS.read_text())["fits"]


def fit_before(now):
    """The newest weights that had seen nothing of `now` or later. None if there are none."""
    return next((fitted for fitted in reversed(fits()) if pd.Timestamp(fitted["until"]) <= now), None)


# ------------------------------------------------------------ learning


def examples(archive, runs, holidays, until):
    """The inputs of each run, with whether each hour was `free`. Only days whose prices were out by `until`."""
    known, tables = known_auction(archive, until, past=True), []
    settled = {}
    for made in runs:
        frame = inputs(archive, made, known_auction(archive, made, past=True), holidays)
        for day in frame["day"].unique():
            if day not in settled:
                settled[day] = free_hours(known, day)
        frame = frame[frame["day"].map(lambda day: settled[day] is not None).astype(bool)]
        if len(frame):
            tables.append(frame.assign(made=made, free=pd.concat([settled[day] for day in frame["day"].unique()]).reindex(frame.index)))
    return pd.concat(tables)


def _regression(X, y, alpha):
    """A logistic regression with weights for the inputs as they are, though it learns from them scaled."""
    from sklearn.linear_model import LogisticRegression

    middle, spread = X.mean(), X.std(ddof=0).replace(0, 1)
    learnt = LogisticRegression(alpha=alpha, max_iter=1000).fit((X - middle) / spread, y)
    weights = pd.Series(learnt.coef_[0], index=X.columns) / spread
    return {"intercept": float(learnt.intercept_[0] - (weights * middle).sum()), "weights": weights.to_dict()}


def fit(table, until):
    table = table[table["band"] != "red"]
    by_hour = _regression(table[list(INPUTS)], table["free"], 10.0)
    days = _by_day(table, _chance(by_hour, table))
    free = table.groupby(["made", "day"])["free"].any()
    about = {"until": until.isoformat(), "runs": int(table["made"].nunique()), "free_days": int(table.loc[table["free"], "day"].nunique())}
    return about | {"hour": by_hour, "day": _regression(days[list(DAY_INPUTS)], free, 1.0)}


def learn(archive, since, until, holidays, path=FITS):
    """Adds weights to the file, learnt from the run of each morning from `since` on and from what was known at `until`."""
    if until - since < FEWEST_DAYS * DAY:
        raise ValueError(f"{(until - since).days} days are too few to learn from. It takes {FEWEST_DAYS}")
    runs = record.counted(archive.run_times(since, until - pd.Timedelta("1s"))).values()
    fitted = fit(examples(archive, runs, holidays, until), until)
    before = json.loads(Path(path).read_text())["fits"] if Path(path).exists() else []
    kept = [other for other in before if other["until"] != fitted["until"]]
    Path(path).write_text(json.dumps({"fits": sorted([*kept, fitted], key=lambda other: pd.Timestamp(other["until"]))}, indent=1) + "\n")
    return fitted


# ------------------------------------------------------------ the file


def forecast(archive, now, holidays, fitted, past=False):
    """What is said at `now` of each day: its entry in the file, and the chances of the days that have any."""
    auction = known_auction(archive, now, past)
    frame = inputs(archive, now, auction, holidays)
    frame = frame[frame["day"].isin([day for day in frame["day"].unique() if free_hours(auction, day) is None])]
    by_hour, by_day = chances(fitted, frame) if len(frame) else (pd.Series(dtype=float), pd.Series(dtype=float))
    entries = []
    for day in pd.date_range(edf_day(pd.DatetimeIndex([now]))[0], today(now) + AHEAD[-1] * DAY, freq="D"):
        free = free_hours(auction, day)
        if free is not None:
            entries.append({"day": f"{day:%Y-%m-%d}", "settled": True, "chance": None, "hours": None, "free": spells(free)})
        elif day in by_day.index:
            said = [{"start": int(at.timestamp()), "chance": None if pd.isna(chance) else round(float(chance), 2)} for at, chance in by_hour.reindex(hours(day)).items()]
            entries.append({"day": f"{day:%Y-%m-%d}", "settled": False, "chance": round(float(by_day[day]), 2), "hours": said, "free": None})
    return entries, by_hour, by_day


def past(archive, auction, now):
    """The last settled days that are over, the newest first, with the chance that was given of each.

    By how many days before. Of those of a day the last before the auction counts, as in record.py. A replayed one gives way to a real one.
    """
    entries = []
    said = archive.free_days(f"{today(now) - 2 * PAST * DAY:%Y-%m-%d}")
    for day in pd.date_range(end=edf_day(pd.DatetimeIndex([now]))[0] - DAY, periods=2 * PAST, freq="D")[::-1]:
        free = free_hours(auction, day)
        if free is None:
            continue
        given, replays = {}, set()
        for made, chance, replayed in sorted(said.get(f"{day:%Y-%m-%d}", []), key=lambda row: (-row[2], row[0])):
            ahead = (day - today(made)).days
            if ahead in AHEAD and made < record.counts_until(today(made)):
                given[ahead] = round(chance, 2)
                (replays.add if replayed else replays.discard)(ahead)
        entries.append({"day": f"{day:%Y-%m-%d}", "free": spells(free), "chance": {str(ahead): given[ahead] for ahead in sorted(given)}} | ({"replayed": True} if replays else {}))
        if len(entries) == PAST:
            break
    return entries


def check(entries):
    if not entries:
        raise output.OutputError("Nothing is known of any day's free hours")
    for entry in entries:
        said = [] if entry["settled"] else [entry["chance"], *(hour["chance"] for hour in entry["hours"] if hour["chance"] is not None)]
        if not all(0 <= chance <= 1 for chance in said):
            raise output.OutputError(f"{entry['day']} has an impossible chance")


def update(archive, folder, now, holidays):
    """Writes the file, and keeps what it says of the days that are not settled. A day that nothing can be said of is left out."""
    entries, by_hour, by_day = forecast(archive, now, holidays, fits()[-1])
    check(entries)
    if by_day.empty:
        log.warning("no chance of free hours could be given for any day: an input is missing or too old")
    output.write_json(Path(folder) / "forecast" / NAME, {"version": VERSION, "made": int(now.timestamp()), "days": entries, "past": past(archive, known_auction(archive, now), now)})
    archive.add_free_chances(now, by_hour, by_day)


def replay(archive, since, until, holidays):
    """For the days before this ran: what it would have said each morning, from only what was public, by weights that had not seen the day. Marked as replayed."""
    real = record.counted(archive.free_runs())
    count = 0
    for day, made in record.counted(archive.run_times(since, until)).items():
        fitted = fit_before(made)
        if day in real or fitted is None:
            continue
        _, by_hour, by_day = forecast(archive, made, holidays, fitted, past=True)
        archive.add_free_chances(made, by_hour, by_day, replayed=True)
        count += len(by_day) > 0
    log.info("replayed the free hours of %d mornings", count)
