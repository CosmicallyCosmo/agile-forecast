"""Fills the archive with what was public in the past.

For each day it takes the releases that a forecast made at each of RUN_TIMES
would have had. The sources say when a forecast was made, but not always when
it was put online. Where that is unclear, a late time is assumed.
"""

import logging
import time

import numpy as np
import pandas as pd

from . import agilepredict, continent, model, residual, sources
from .archive import WEATHER_SETTLED, run_moments
from .prices import LONDON

log = logging.getLogger(__name__)

EMBEDDED_ARCHIVES = {
    2025: "fc13df13-2dad-4a1c-b9e3-4569efba4955",
    2026: "31861619-0b86-47ba-bac2-d008a760af54",
}
FAR_DEMAND_ARCHIVE = "4dd712a2-ee2c-455d-a9c0-9d3564c80fa0"

# The file has been seen 25 minutes after the forecast's own time.
EMBEDDED_DELAY = pd.Timedelta(minutes=40)
# Made at about 09:45, but its file has been seen to change at 16:20.
FAR_DEMAND_DELAY = pd.Timedelta(hours=8)
# Only the date is given. The file has been seen to change at 11:20.
CAPACITY_HOUR = 13
NATIONAL_GAS_DELAY = pd.Timedelta(hours=36)
ELEXON_DELAY = pd.Timedelta(minutes=5)
# A run of a weather model comes out some hours after the time it starts from.
WEATHER_DELAY = pd.Timedelta(hours=8)
PREVIOUS_RUNS = "https://previous-runs-api.open-meteo.com/v1/forecast"
# The newest figure has been seen 25 minutes after its time.
FRENCH_DELAY = pd.Timedelta(hours=1)
# SMARD does not say when it put a figure online, so each is taken to have been public this long after its hour ended.
# Its file of 00:31 UTC one Sunday ended with Germany's Friday, and nothing of Saturday was out by 03:10.
GERMAN_DELAY = pd.Timedelta("48h")
# Between requests, to go easy on public services.
PAUSE_S = 0.5
# Open-Meteo counts a request by how much it asks for, and allows so many a minute. A month of weather by age, at all
# the places of the continent, asks for a lot.
WEATHER_PAUSE_S = 15
# The weather by place, of three models, asks for far more. So a year takes two hours, and most of what is allowed in a day.
PLACE_PAUSE_S = 260
# Britain's figures come out at the end of their half hour, and France's within an hour: see FRENCH_DELAY.
BRITISH_DELAY = pd.Timedelta(hours=1)


def issue_time(stamp, first_start):
    """The true time of an embedded forecast.

    Its stamp was in London time until some point in 2026 and in UTC since, and
    does not say which. Its first half hour, always in UTC, begins at about the
    time it was made, so a stamp an hour ahead of that is in summer time.
    """
    stamp = pd.Timestamp(stamp).tz_localize("UTC")
    local = stamp.tz_localize(None).tz_localize(LONDON, ambiguous=True, nonexistent="shift_forward").tz_convert("UTC")
    return min((stamp, local), key=lambda moment: abs(moment - first_start))


def embedded_releases(year, since, until):
    """When each release of a year became public, by its stamp."""
    listing = sources.neso_sql(
        'SELECT "Forecast_Datetime" AS stamp, min("DATE_GMT"::text || \' \' || "TIME_GMT"::text) AS first '
        f'FROM "{EMBEDDED_ARCHIVES[year]}" WHERE "Forecast_Datetime" >= \'{since:%Y-%m-%d}\' '
        f'AND "Forecast_Datetime" < \'{until:%Y-%m-%d}\' GROUP BY 1'
    )
    known = {}
    for row in listing.itertuples():
        end = pd.Timestamp(f"{row.first[:10]} {row.first.split(' ')[-1][:5]}", tz="UTC")
        known[row.stamp] = issue_time(row.stamp, end - sources.HALF_HOUR) + EMBEDDED_DELAY
    return known


def embedded(archive, since, until, batch=28):
    """The tables take seconds to search however little is asked for, so a week's releases are asked for at once."""
    known = {}
    for year in EMBEDDED_ARCHIVES:
        # In months, as a list cannot have more than 32,000 rows, and so that no search takes long.
        for month in pd.date_range(f"{year}-01-01", f"{year}-12-01", freq="MS"):
            following = month + pd.DateOffset(months=1)
            if following >= since - pd.Timedelta("1D") and month <= until:
                known |= {(year, stamp): at for stamp, at in embedded_releases(year, month, following).items()}
                time.sleep(PAUSE_S)
    releases = pd.Series(known).sort_values()
    wanted = {year: [] for year in EMBEDDED_ARCHIVES}
    for day in pd.date_range(since, until, freq="D"):
        for moment in run_moments(day):
            usable = releases[releases <= moment]
            if len(usable) and moment - usable.iloc[-1] < pd.Timedelta("12h"):
                year, stamp = usable.index[-1]
                if stamp not in wanted[year]:
                    wanted[year].append(stamp)
            else:
                log.warning("%s: no recent embedded forecast", moment)
    for year, stamps in wanted.items():
        for first in range(0, len(stamps), batch):
            chosen = stamps[first : first + batch]
            rows = sources.neso_sql(
                'SELECT "Forecast_Datetime","DATE_GMT","TIME_GMT","EMBEDDED_SOLAR_FORECAST","EMBEDDED_WIND_FORECAST" '
                f'FROM "{EMBEDDED_ARCHIVES[year]}" WHERE "Forecast_Datetime" IN ({", ".join(repr(stamp) for stamp in chosen)}) LIMIT 32000'
            )
            if len(rows) >= 32000:
                raise sources.SourceError("A batch of the embedded forecast was cut short")
            for stamp, release in rows.groupby("Forecast_Datetime"):
                archive.add_forecast("embedded", known[(year, stamp)], sources.parse_embedded(release))
            log.info("embedded until %s", chosen[-1])
            time.sleep(PAUSE_S)


def near_demand(archive, since, until):
    for day in pd.date_range(since, until, freq="D"):
        try:
            releases = sources.near_demand(day)
        except sources.SourceError as error:
            log.warning("%s: %s", day.date(), error)
            continue
        for moment in run_moments(day):
            usable = releases[releases["published"] <= moment - ELEXON_DELAY]
            if len(usable):
                archive.add_forecast("near_demand", moment, agilepredict.pick_near_demand(usable).to_frame())
        time.sleep(PAUSE_S)
        log.info("near demand %s", day.date())


def far_demand(archive, since, until):
    for month in pd.date_range(since.replace(day=1), until, freq="MS"):
        points = sources.neso_sql(
            'SELECT "FORECAST_TIMESTAMP","TARGETDATE","CP_ST_TIME","CP_END_TIME","FORECASTDEMAND" '
            f'FROM "{FAR_DEMAND_ARCHIVE}" WHERE "FORECAST_TIMESTAMP" >= \'{month:%Y-%m-%d}\' '
            f'AND "FORECAST_TIMESTAMP" < \'{month + pd.DateOffset(months=1):%Y-%m-%d}\' LIMIT 32000'
        )
        for stamp, release in points.groupby("FORECAST_TIMESTAMP"):
            made = pd.to_datetime(stamp, utc=True)
            archive.add_forecast("far_demand", made + FAR_DEMAND_DELAY, sources.far_demand_from_points(release))
        log.info("far demand %s", f"{month:%Y-%m}")
        time.sleep(PAUSE_S)


def gas(archive, since, until):
    now = pd.Timestamp.now(tz="UTC")
    if model.GAS == "yahoo":
        archive.add_gas("yahoo", sources.yahoo_closes(sources.yahoo(since.tz_localize("UTC"), now)))
    british = sources.national_gas(since, until)
    # It publishes the whole month again each day, so the time it gives is not that of the first time. That is at 11:41 UTC the day after.
    first = pd.to_datetime(british["day"], utc=True) + NATIONAL_GAS_DELAY
    archive.add_gas("national-gas", british.assign(known=first)[(first <= now).to_numpy()])


def capacity(archive, since):
    """Only NESO's. For the days since it stopped there is what each run kept of Elexon's."""
    issues = sources.capacity_since(since)
    if issues.empty:
        log.warning("NESO has published no capacity since %s", since.date())
    for published, release in issues.groupby("published"):
        known = pd.Timestamp(f"{published} {CAPACITY_HOUR}:00", tz=LONDON)
        archive.add_capacity(known, release.set_index("day")["capacity"].to_dict())


def _each_run(archive, table, releases, day):
    """Keeps the release that each run of the day would have used."""
    published = pd.DatetimeIndex(sorted(releases))
    for moment in run_moments(day):
        usable = published[published <= moment - ELEXON_DELAY]
        if len(usable):
            archive.add_forecast(table, usable[-1] + ELEXON_DELAY, releases[usable[-1]])


def wind_and_margin(archive, since, until):
    for day in pd.date_range(since, until, freq="D"):
        midnight = day.tz_localize("UTC")
        for table, fetch in (("wind", sources.wind), ("margin", sources.margin)):
            try:
                _each_run(archive, table, fetch(midnight, midnight + pd.Timedelta("1D")), day)
            except sources.SourceError as error:
                log.warning("%s: %s", day.date(), error)
            time.sleep(PAUSE_S)
        log.info("wind and margin %s", day.date())


def availability(archive, since, until):
    for day in pd.date_range(since, until, freq="D"):
        midnight = day.tz_localize("UTC")
        try:
            history = sources.availability_history(midnight, midnight + pd.Timedelta("1D"))
        except sources.SourceError as error:
            log.warning("%s: %s", day.date(), error)
            continue
        history = history[history["fuel"].isin(sources.FUELS)]
        published = pd.DatetimeIndex(sorted(history["published"].unique()))
        for moment in run_moments(day):
            usable = published[published <= moment - ELEXON_DELAY]
            if len(usable):
                archive.add_availability(usable[-1] + ELEXON_DELAY, history[history["published"] == usable[-1]])
        time.sleep(PAUSE_S)
        log.info("availability %s", day.date())


def weather(archive, since, until, chunk="27D"):
    """Open-Meteo keeps what was forecast 1 to 7 days before each hour.

    A forecast made at a moment gets, for each hour, the value of the latest of
    those that was sure to be out: made at least WEATHER_DELAY before it. In use
    it gets the newest, so its weather is a little better than what it learnt from.
    """
    first = since
    while first <= until:
        last = min(first + pd.Timedelta(chunk), until)
        days = {"start_date": f"{first:%Y-%m-%d}", "end_date": f"{min(last + pd.Timedelta('8D'), until + pd.Timedelta('1D')):%Y-%m-%d}"}
        ages = [f"_previous_day{age}" for age in range(1, 8)]
        by_age = [pd.concat(parts, axis=1) for parts in zip(sources.weather(days, PREVIOUS_RUNS, ages), sources.continental_weather(days, PREVIOUS_RUNS, ages))]
        time.sleep(WEATHER_PAUSE_S)
        for day in pd.date_range(first, last, freq="D"):
            for moment in run_moments(day):
                archive.add_forecast("weather", moment, weather_as_of(by_age, moment))
        log.info("weather until %s", last.date())
        first = last + pd.Timedelta("1D")


def weather_as_of(by_age, moment):
    index = by_age[0].index
    # A run's forecast can begin up to an hour before it.
    index = index[(index >= moment.floor("30min") - pd.Timedelta("1h")) & (index < moment + pd.Timedelta("7D"))]
    ages = np.ceil((index - moment + WEATHER_DELAY) / pd.Timedelta("1D")).astype(int)
    parts = [by_age[age - 1].reindex(index[ages == age]) for age in range(1, 8)]
    return pd.concat(parts).sort_index()


def french_nuclear(archive, since, until):
    """The older figures have been revised, so they differ a little from what could be read at the time."""
    since, until = since.tz_localize("UTC"), (until + pd.Timedelta("1D")).tz_localize("UTC")
    for dataset in (sources.FRANCE_NOW, sources.FRANCE_BEFORE):
        try:
            mw = sources.french_nuclear(since, until, dataset)
        except sources.SourceError as error:
            log.warning("%s: %s", dataset, error)
            continue
        # The first dataset's figures stay where both have one.
        archive.add_french_nuclear(mw.index + FRENCH_DELAY, mw)
        log.info("French nuclear from %s to %s", mw.index[0], mw.index[-1])


def german_load(archive, since):
    """Germany's residual load, as SMARD has it now: revised since, so a little other than what could be read at the time.

    A figure that is not GERMAN_DELAY old is public all the same, as it is here.
    """
    load = sources.german_residual_load(since.tz_localize("UTC"), PAUSE_S)
    known, now = load.index + pd.Timedelta("1h") + GERMAN_DELAY, pd.Timestamp.now(tz="UTC").floor("s")
    archive.add_german_residual_load(known.where(known <= now, now), load)
    log.info("German residual load from %s to %s", load.index[0], load.index[-1])


def german_forecasts(archive, since, until):
    """What continent.py would have said at each run of the past, from the weather and the loads that were public then.

    Its model is made again at the first run of each month only, from what was public before that run, and serves the
    month. Made at every run it would differ little and take hours. While there is too little to learn from, each run tries.
    """
    fitted, month = None, None
    for moment in archive.run_times(since.tz_localize("UTC"), (until + pd.Timedelta("1D")).tz_localize("UTC")):
        if fitted is None or f"{moment:%Y-%m}" != month:
            fitted, month = continent.fit(archive, moment), f"{moment:%Y-%m}"
            log.info("German residual load forecast from %s: %s", moment, "nothing to learn from yet" if fitted is None else "a new model")
        if fitted is not None:
            continent.keep_forecast(archive, moment, fitted)


def continent_alone(archive, since, until):
    """For an archive that has the rest: the continent's weather in the releases it has, Germany's load and the forecasts of it."""
    since, until = pd.Timestamp(since), pd.Timestamp(until)
    weather(archive, since, until)
    german_load(archive, since)
    german_forecasts(archive, since, until)


def residual_load(archive, since, until):
    """What France and Britain used, less wind, and in France sun. France's older figures have been revised."""
    since, until = since.tz_localize("UTC"), min((until + pd.Timedelta("1D")).tz_localize("UTC"), pd.Timestamp.now(tz="UTC").floor("s"))
    for dataset in (sources.FRANCE_NOW, sources.FRANCE_BEFORE):
        try:
            load = sources.french_residual_load(since, until, dataset)
            archive.add_residual_load("fr", load.index + FRENCH_DELAY, load)
        except sources.SourceError as error:
            log.warning("%s: %s", dataset, error)
        time.sleep(PAUSE_S)
    for first in pd.date_range(since, until, freq="27D"):
        load = sources.british_residual_load(first, min(first + pd.Timedelta("27D"), until))
        archive.add_residual_load("gb", load.index + BRITISH_DELAY, load)
        time.sleep(PAUSE_S)
    log.info("residual load of France and Britain until %s", until)


def residual_forecasts(archive, since, until, chunk="27D", bank_holidays=None):
    """What residual.py would have said at each run of the past, from the weather by place and the loads that were public then.

    As with Germany's in `german_forecasts`, the models are made at the first run of each month and serve the month. They
    take what there is to learn from, down to continent.MIN_DAYS, or there would be nothing in the first year.
    """
    holidays = sources.bank_holidays() if bank_holidays is None else bank_holidays
    models, month, first = {}, None, since
    runs = pd.DatetimeIndex(archive.run_times(since.tz_localize("UTC"), (until + pd.Timedelta("1D")).tz_localize("UTC")))
    while first <= until:
        last = min(first + pd.Timedelta(chunk), until)
        days = {"start_date": f"{first:%Y-%m-%d}", "end_date": f"{min(last + pd.Timedelta('8D'), until + pd.Timedelta('1D')):%Y-%m-%d}"}
        newest, *by_age = place_weather_by_age(days)
        # The weather to learn from runs up to the next chunk's, and only what had settled by now.
        settled = newest[newest.index + WEATHER_SETTLED <= pd.Timestamp.now(tz="UTC")]
        archive.add_place_weather(settled.index + WEATHER_SETTLED, settled)
        for moment in runs[(runs >= first.tz_localize("UTC")) & (runs < (last + pd.Timedelta("1D")).tz_localize("UTC"))]:
            if f"{moment:%Y-%m}" != month:
                models, month = {}, f"{moment:%Y-%m}"
            fitted = residual.fit(archive, moment, holidays, continent.MIN_DAYS, [area for area in residual.AREAS if area not in models])
            if fitted:
                models |= fitted
                log.info("new models from %s: %s", moment, ", ".join(fitted))
            residual.keep_forecast(archive, moment, weather_as_of(by_age, moment), holidays, models)
        first = last + pd.Timedelta("1D")


def place_weather_by_age(days):
    """The newest there was of each half hour, and what was forecast 1 to 7 days before it. In two requests, with a pause after each."""
    tables = []
    for suffixes in (["", *(f"_previous_day{age}" for age in range(1, 4))], [f"_previous_day{age}" for age in range(4, 8)]):
        tables += sources.place_weather(days, PREVIOUS_RUNS, suffixes)
        time.sleep(PLACE_PAUSE_S)
    return tables


def residual_alone(archive, since, until):
    """For an archive that has the rest, Germany's load included."""
    since, until = pd.Timestamp(since), pd.Timestamp(until)
    residual_load(archive, since, until)
    residual_forecasts(archive, since, until)


def backfill(archive, since, until):
    since, until = pd.Timestamp(since), pd.Timestamp(until)
    archive.add_agile(sources.agile_without_vat(since.tz_localize("UTC"), (until + pd.Timedelta("2D")).tz_localize("UTC")))
    archive.add_auction(sources.auction_since(since))
    gas(archive, since - pd.Timedelta("10D"), until)
    capacity(archive, since - pd.Timedelta("7D"))
    far_demand(archive, since - pd.Timedelta("14D"), until)
    near_demand(archive, since, until)
    wind_and_margin(archive, since, until)
    availability(archive, since, until)
    weather(archive, since, until)
    french_nuclear(archive, since, until)
    embedded(archive, since, until)
    german_load(archive, since)
    german_forecasts(archive, since, until)
    if model.RESIDUAL:
        residual_alone(archive, since, until)
