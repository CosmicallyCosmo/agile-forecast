"""Forecasts of the residual load of Germany, France and Britain, from the mean of three weather models.

A residual load is demand less wind and sun: what other power stations have to make. For France its reactors are taken
off too, and for Britain only the wind farms that Elexon meters. continent.py has such a forecast of Germany alone, from one
weather model and four means over places. These have the weather of each place, so they are nearer to what happens.

A small model for each area learns what its load was from the weather of the same time. What they say at each run is kept
as a release, like any other forecast, and the price model learns from those as they were made. AGILE_RESIDUAL=0 leaves it
all out, requests included.
"""

import pandas as pd
from dateutil.easter import easter
from lightgbm import LGBMRegressor

from . import sources
from .continent import HALF_HOUR, MAX_AGE, PARAMS
from .prices import LONDON

# The inputs that this gives, by the area of sources.PLACES that each is of, and that area's clock.
AREAS = {"de_mm": ("de", "Europe/Berlin"), "fr_mm": ("fr", "Europe/Paris"), "gbn_mm": ("gb", LONDON)}
LEARN_DAYS = 365
# With less than this to learn from an area gets no forecast. A year has every season: with half of one, what was said of
# France and Britain in November 2026 was out by twice as much.
LEAST_DAYS = 330
# The days off of the continent's areas: those with a fixed date, and those that move, in days from Easter Sunday. Germany's
# are the ones that every state has, and 24 and 31 December, when it uses as little as on a day off. France's are those in law.
DAYS_OFF = {
    "de": (("01-01", "05-01", "10-03", "12-24", "12-25", "12-26", "12-31"), (-2, 1, 39, 50)),
    "fr": (("01-01", "05-01", "05-08", "07-14", "08-15", "11-01", "11-11", "12-25"), (1, 39, 50)),
}


def continental_holidays(code, years):
    """The days off of Germany, `de`, or France, `fr`."""
    dates, from_easter = DAYS_OFF[code]
    fixed = [f"{year}-{day}" for year in years for day in dates]
    moving = [f"{pd.Timestamp(easter(year)) + pd.Timedelta(days=days):%Y-%m-%d}" for year in years for days in from_easter]
    return {*fixed, *moving}


def features(weather, area, bank_holidays):
    """The weather of each half hour at each place of an area, its means, and where the half hour is in the day, the week and the year there.

    `bank_holidays` are Britain's. Half hours that lack the weather of a place are left out.
    """
    code, zone = AREAS[area]
    columns = [name for name in sources.PLACE_COLUMNS if name.startswith(f"{code}_")]
    frame = weather[columns].dropna()
    for quantity in sources.PLACE_QUANTITIES:
        frame[quantity] = frame[[name for name in columns if name.endswith(f"_{quantity}")]].mean(axis=1)
    local = frame.index.tz_convert(zone)
    holidays = bank_holidays if zone == LONDON else continental_holidays(code, sorted(set(local.year)))
    off, day_of_week = local.strftime("%Y-%m-%d").isin(holidays), local.day_of_week
    if code == "de":
        # A year has too few days off to learn them from alone, so they count as Sundays. On past days off that made Germany's
        # forecast better on 11 of 13, but France's and Britain's on no more than half.
        day_of_week = day_of_week.where(~off, 6)
    clock = {"hour": local.hour + local.minute / 60, "day_of_week": day_of_week, "day_of_year": local.day_of_year}
    return frame.assign(**clock, holiday=off.astype(int))


def history(archive, now, area, bank_holidays, least=None):
    """The last LEARN_DAYS of half hours whose load and weather were public at `now`. None with under `least` days of them, or LEAST_DAYS."""
    if area == "de_mm":
        hourly = archive.german_residual_load_as_of(now)
        load = pd.concat([hourly, hourly.set_axis(hourly.index + HALF_HOUR)])
    else:
        load = archive.residual_load_as_of(AREAS[area][0], now)
    weather = archive.place_weather_as_of(now, now - pd.Timedelta(days=LEARN_DAYS))
    examples = features(weather, area, bank_holidays).join(load.rename("load"), how="inner")
    return examples if len(examples) >= (least or LEAST_DAYS) * 48 else None


def fit(archive, now, bank_holidays, least=None, areas=tuple(AREAS)):
    """The model of each area as it could have been made at `now`, for those that have enough to learn from."""
    models = {}
    for area in areas:
        examples = history(archive, now, area, bank_holidays, least)
        if examples is not None:
            models[area] = LGBMRegressor(**PARAMS).fit(examples.drop(columns="load"), examples["load"])
    return models


def keep_forecast(archive, moment, weather, bank_holidays, models=None):
    """Stores what the run at `moment` says of every half hour that `weather`, its forecast by place, covers. Without `models`, they are made as of `moment`."""
    models = fit(archive, moment, bank_holidays) if models is None else models
    said = {}
    for area, model in models.items():
        inputs = features(weather, area, bank_holidays)
        if len(inputs):
            said[area] = pd.Series(model.predict(inputs), index=inputs.index)
    if "fr_mm" in said:
        # The reactors are taken to go on as they are. Without a figure of them there is nothing to say of France.
        reactors = archive.french_nuclear_as_of(moment)
        said["fr_mm"] = said["fr_mm"] - (float("nan") if reactors is None else reactors)
    if said:
        # Whole MW take half the room.
        archive.add_forecast("residual", moment, pd.DataFrame(said).sort_index().round())


def release(archive, moment):
    """What was last said at `moment`: at this run, or at the one before if this one could not. None if that is too old."""
    said = archive.as_of("residual", moment, MAX_AGE)
    # An area of which it says nothing comes as a column of None, which no model takes.
    return None if said is None else said.astype(float)
