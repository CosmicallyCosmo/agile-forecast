"""A forecast of Germany's residual load, its demand less its wind and sun, made from the weather forecast alone.

When the wind blows and the sun shines there, power is cheap on the continent, and Britain's cables bring that price
here: most of all when it is low or below nothing. Nobody publishes this forecast as far ahead as the weather is known,
so a small model makes it. It learns what the load was from what the weather forecast said of each half hour.

What it says at each run is kept as a release, like any other forecast. The price model learns from those as they were
made, so nothing in them comes from after their time.
"""

import pandas as pd
from lightgbm import LGBMRegressor

HALF_HOUR = pd.Timedelta("30min")
BERLIN = "Europe/Berlin"
# The columns of the weather that sources.CONTINENT describes.
WEATHER = ["de_sea_cf", "de_land_cf", "de_rad", "de_temp"]
PARAMS = {
    "n_estimators": 400,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 40,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "n_jobs": 1,
    "random_state": 1,
    "verbose": -1,
}
# With less than this to learn from it says nothing, and the price model does without.
MIN_DAYS = 60
# How old the weather it is made from can be, and how old it can be itself: as the price model has its weather.
MAX_AGE = "12h"


def features(weather):
    """The weather of each half hour, and where it is in the day, the week and the year on Germany's clock.

    The count of days is left out: trees cannot follow a trend past the last day they saw.
    """
    local = weather.index.tz_convert(BERLIN)
    return weather[WEATHER].assign(hour=local.hour + local.minute / 60, day_of_week=local.day_of_week, day_of_year=local.day_of_year)


def history(archive, now):
    """Every half hour whose load was public at `now`, with what the newest weather release before it said of it. None with under MIN_DAYS of them.

    SMARD's figure is the mean of an hour, which both of its halves get.
    """
    hourly = archive.german_residual_load_as_of(now)
    if len(hourly) < MIN_DAYS * 24:
        return None
    load = pd.concat([hourly, hourly.set_axis(hourly.index + HALF_HOUR)]).rename("load")
    examples = features(archive.shortest_lead("weather", now, WEATHER)).join(load, how="inner")
    return examples if len(examples) >= MIN_DAYS * 48 else None


def fit(archive, now):
    """The model as it could have been made at `now`, or None."""
    examples = history(archive, now)
    return None if examples is None else LGBMRegressor(**PARAMS).fit(examples.drop(columns="load"), examples["load"])


def keep_forecast(archive, moment, fitted=None):
    """Stores what the run at `moment` says of every half hour that its weather release covers, in MW. Without `fitted`, the model is made as of `moment`.

    The weather is the newest release at `moment` that has the continent's columns: this run's, or the one before if its
    request failed. A run from before these columns were fetched finds them in the release that `backfill` made for its
    hour. Nothing is stored without the weather or the model.
    """
    weather = archive.as_of("weather", moment, MAX_AGE, having=WEATHER[0])
    weather = None if weather is None else weather[WEATHER].dropna()
    if weather is None or not len(weather):
        return
    fitted = fit(archive, moment) if fitted is None else fitted
    if fitted is not None:
        archive.add_forecast("continent", moment, pd.DataFrame({"de_resid": fitted.predict(features(weather))}, index=weather.index))
