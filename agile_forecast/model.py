"""The inputs of each forecast, the training on them, and the bundle a model travels in.

`train` writes a bundle and `predict` reads one, so another model can take this
one's place. What happens in between is AgilePredict's: see agilepredict.py.
It has thirteen inputs more than AgilePredict, where the archive has them: see continent.py, residual.py and shape.py.
Half of the forecast is of a second set of its models that learns from years and not weeks: see `daily_forecasts` and `fit_long`.
"""

import hashlib
import importlib.metadata
import json
import os
import platform
import tarfile
import tempfile
import warnings
from pathlib import Path

import joblib
import pandas as pd

from . import agilepredict, continent, residual, shape
from .prices import LONDON, day_ahead_from_agile

# The inputs worked out from the time alone.
TIME = ("peak", "time", "days_ago", "weekend", "bank_holiday")
HALF_HOUR = pd.Timedelta("30min")
# As many days as AgilePredict predicts, from the day of the update.
HORIZON = pd.Timedelta("14D")
# The site shows 7 days, from the one it is looked at in. That can be the day after the update, so it takes one more.
SHOWN_DAYS = 8
# AgilePredict makes no forecast for a half hour without these. It lets the trees see a gap in the others.
NEEDED = ["bm_wind", "gas_ttf"]
# The inputs that a half hour without one is not predicted from: the trees would take the gap for a very low figure.
GAPS = ("resid_demand", "gas_ttf", "de_resid", *residual.AREAS)
# Where the price of gas comes from: `yahoo`, which AgilePredict uses, or `national-gas`. A model learns from only one.
GAS = os.environ.get("AGILE_GAS", "national-gas")
if GAS not in ("yahoo", "national-gas"):
    raise SystemExit(f"AGILE_GAS is {GAS}, which is neither yahoo nor national-gas")
# How many days of past forecasts to learn from. AgilePredict takes 60. A year has more of the rare days: when 2026 was
# forecast again day by day, it called 31% of the half hours at 0p or less a day ahead, and 60 days 13%.
TRAIN_DAYS = int(os.environ.get("AGILE_TRAIN_DAYS", agilepredict.MAX_DAYS))
if TRAIN_DAYS < 1:
    raise SystemExit(f"AGILE_TRAIN_DAYS is {TRAIN_DAYS}, and has to be at least 1")
# Half of the forecast is of a second set of the same models, which learns from one forecast a day of all the past in the
# archive, up to this many days. 0 leaves it out. README.md says what it is worth.
LONG_DAYS = int(os.environ.get("AGILE_LONG_DAYS", 730))
# With fewer days than this in the archive there is no second set. It was tested with 240 and more.
LONG_LEAST = 200
# Its forest gets larger leaves, or it would take a lot of memory: there are up to 35,000 half hours to learn from.
LONG_FOREST = agilepredict.EXTRA_TREES_REGRESSOR_PARAMS | {"min_samples_leaf": 40}
# What the second set says alone is only told from a past of this many days, as `cheap` in shadow.py was tested with a year or more.
ALONE_LEAST = 330
# Forecasts of the residual load of Germany, France and Britain from three weather models: see residual.py. 0 leaves them out.
RESIDUAL = os.environ.get("AGILE_RESIDUAL", "1") != "0"
# How each half hour compares with the rest of its day: see shape.py. It needs the residual loads. 0 leaves it out.
SHAPE = os.environ.get("AGILE_SHAPE", "1") != "0"
# How long a price of gas can stand in for the next. It covers a long weekend.
GAS_USABLE = pd.Timedelta("6D")
PRICES = ["day_ahead", "day_ahead_low", "day_ahead_high"]
# How far below and above the forecast the real price of a half hour may be, in GBP/MWh: a tenth of them were further out
# on each side. By how many days in London after the forecast the half hour is. From the forecasts of 28 September to
# 26 December 2026, made again with `remake-record`. They held 84% to 88% of the prices of the 84 days before
# those, which were calmer. AgilePredict's band, from how the model did on half hours near those it learnt from, held 47% to 53%.
BAND = {1: (24, 21), 2: (30, 27), 3: (34, 31), 4: (40, 32), 5: (53, 36), 6: (55, 37)}
# The same for the hourly auction's price, against the half-hourly one that Agile follows, since October 2026.
AUCTION_BAND = (13, 12)
# Octopus's own price is certain. This is AgilePredict's.
AGILE_BAND = (1, 1)
FORMAT = 8
LIBRARIES = ("numpy", "pandas", "scipy", "scikit-learn", "catboost", "lightgbm", "joblib")


class BundleError(Exception):
    """The bundle is damaged, or was made with other versions of the libraries."""


# ------------------------------------------------------------ when prices are out


def price_out(starts):
    """When Octopus gives out the price of each half hour, at the earliest: at 16:00 the day before. Its days begin at 23:00."""
    day = (starts.tz_convert(LONDON).tz_localize(None) + pd.Timedelta("1h")).normalize()
    return (day - pd.Timedelta("8h")).tz_localize(LONDON).tz_convert("UTC")


def auction_out(starts):
    """When NESO has the hourly auction's price of each half hour: at 11:30 UTC the day before."""
    day = (starts.tz_convert(LONDON).tz_localize(None) + pd.Timedelta("1h")).normalize()
    return (day - pd.Timedelta("1D")).tz_localize("UTC") + pd.Timedelta("11h30min")


def day_ahead(archive):
    """The price behind every Agile price there is. Where the cap hides it, Octopus's export price gives it away."""
    prices = day_ahead_from_agile(archive.agile())
    return prices.fillna(archive.uncapped().reindex(prices.index)).dropna()


def known_prices(archive, now, past=False):
    """Agile's prices, and the hourly auction's for the half hours after them, both as day-ahead prices.

    `past` leaves out what was not out yet at `now`. An hour is allowed for Octopus to be late.
    """
    agile, auction = day_ahead(archive), archive.auction()
    if past:
        agile = agile[price_out(agile.index) + pd.Timedelta("1h") <= now]
        auction = auction[auction_out(auction.index) <= now]
    return agile, auction[auction.index > agile.index[-1]]


# ------------------------------------------------------------ inputs


def _by_day(series, days):
    """Days without a figure get the one before, or the first there is."""
    return series.reindex(sorted(set(series.index) | set(days))).ffill().bfill().reindex(days).to_numpy()


def metered_wind(archive, moment, missing):
    """NESO's forecast for 14 days, with its day-ahead one in place of it where there is one.

    Nobody has old copies of these, so before there were runs it is Elexon's copy, which ends 2 to 3 days ahead.
    """
    wind = archive.as_of("wind_14_days", moment, "12h")
    if wind is None:
        wind = archive.as_of("wind", moment, "12h")
        return pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC")) if wind is None else wind["bm_wind"]
    day_ahead = archive.as_of("wind_day_ahead", moment, "12h")
    if day_ahead is None or "wind day ahead" in missing:
        return wind["bm_wind"]
    day_ahead = day_ahead["bm_wind"]
    return day_ahead[day_ahead > 0].combine_first(wind["bm_wind"])


def shown_until(moment):
    """The end of the last day that the site may show of a forecast made at `moment`: a midnight in London."""
    return (moment.tz_convert(LONDON).normalize() + pd.DateOffset(days=SHOWN_DAYS)).tz_convert("UTC")


def carry_on_embedded(archive, moment, embedded, wind):
    """Embedded wind and solar up to `shown_until`, for when NESO's forecast ends sooner. One that does not is left as it is.

    In December 2026 it had nothing past the end of the year. The rest is worked out from it and the one of 6 days before:
    solar is the mean at that time of day, and wind keeps its share of `wind`, that of the metered wind farms.
    """
    index = pd.date_range(embedded.index[0], shown_until(moment) - 2 * HALF_HOUR, freq=HALF_HOUR, name=embedded.index.name)
    index = index[index > embedded.index[-1]]
    if not len(index):
        return embedded
    before = moment - pd.Timedelta("6D")
    earlier = archive.as_of("embedded", before, "12h")
    known = embedded if earlier is None else embedded.combine_first(earlier)
    farms = wind.combine_first(metered_wind(archive, before, [])).reindex(known.index).dropna()
    share = known["wind"].reindex(farms.index).sum() / farms.sum() if len(farms) else float("nan")
    solar = known["solar"].groupby(known.index.time).mean()
    rest = pd.DataFrame({"solar": solar.reindex(index.time).to_numpy(), "wind": (share * wind.reindex(index)).fillna(known["wind"].mean())}, index=index)
    return pd.concat([embedded, rest])


def inputs(archive, moment, missing=None, late=HALF_HOUR):
    """What a forecast made at `moment` could have known, by half hour, as AgilePredict stores it. None if a part it cannot do without is missing.

    NESO labels a half hour by its end. AgilePredict takes that for its start,
    in embedded wind and solar and in the demand of later days, so this does too:
    they come `late`. With 0 they are at the time they are for.
    Its forecasts begin where the embedded one does, up to an hour ago.

    `missing` names what the run at `moment` could not fetch, if the archive does not have that yet. AgilePredict goes on
    without French nuclear output, weather or capacity then, and takes British nuclear power for 0, so older figures are not used.
    """
    missing = (archive.missing_at(moment) or []) if missing is None else missing
    embedded = archive.as_of("embedded", moment, "12h")
    near = archive.as_of("near_demand", moment, "12h")
    far = archive.as_of("far_demand", moment, "7D")
    capacity = archive.capacity_as_of(moment)
    if embedded is None or near is None or far is None:
        return None
    wind = metered_wind(archive, moment, missing)
    frame = carry_on_embedded(archive, moment, embedded, wind).shift(freq=late).rename(columns={"wind": "emb_wind"})
    demand = pd.concat([near["demand"], far["demand"].shift(freq=late)], axis=1).sort_index().asfreq(HALF_HOUR)
    frame["demand"] = agilepredict.combine_demand(demand).reindex(frame.index)
    frame["bm_wind"] = wind.reindex(frame.index)
    frame = frame[frame.index < moment.normalize() + HORIZON].copy()
    frame["dispatchable_capacity"] = float("nan") if "capacity" in missing else capacity.reindex(frame.index.strftime("%Y-%m-%d")).to_numpy()
    nuclear = archive.availability_as_of(moment, ["NUCLEAR"])
    frame["nuclear"] = _by_day(nuclear, frame.index.tz_convert(LONDON).strftime("%Y-%m-%d")) if len(nuclear) and "availability" not in missing else 0.0
    close = archive.gas_as_of(GAS, moment)
    recent = close is not None and moment.timestamp() - close[1] <= GAS_USABLE.total_seconds()
    frame["gas_ttf"] = close[0] if recent else float("nan")
    mw = archive.french_nuclear_as_of(moment)
    frame["fr_nuclear"] = float("nan") if mw is None or "French nuclear" in missing else mw
    weather = archive.as_of("weather", moment, "12h")
    for name in ("fr_wind", "fr_rad", "eu_wind_cf"):
        frame[name] = float("nan") if weather is None or "weather" in missing else weather[name].reindex(frame.index)
    # Ours, and not among AgilePredict's inputs: what continent.py said at this run, or else at the one before.
    german = archive.as_of("continent", moment, continent.MAX_AGE)
    frame["de_resid"] = float("nan") if german is None else german["de_resid"].reindex(frame.index)
    said = residual.release(archive, moment) if RESIDUAL else None
    for area in residual.AREAS:
        frame[area] = float("nan") if said is None else said[area].reindex(frame.index)
    return frame.dropna(subset=["solar", "emb_wind", "demand"])


def next_day(made):
    """From when to when AgilePredict learns from a forecast: the 24 hours from 22:00 in London."""
    start = made.tz_convert(LONDON).normalize() + pd.Timedelta("22h")
    return start, start + pd.Timedelta("24h")


def with_shape(frame, now):
    """`frame`, the forecast of `now`, with the shape of each day. What is left of today is kept apart: the tests that chose these inputs began with tomorrow."""
    return shape.add(frame, frame.index, days_ahead(frame.index, now) >= 1)


def past_forecasts(archive, now, cache=None):
    """The inputs of every forecast of the last weeks, and a list of the forecasts, in the shape of AgilePredict's tables.

    `cache`, a dictionary, keeps them from one call to the next.

    AgilePredict does not store half hours without a wind forecast or a gas price, nor forecasts of under 200 half hours.
    Here a forecast that is short of either keeps the half hours it has. Otherwise none of the rebuilt past would be left.
    """
    cache = {} if cache is None else cache
    data, forecasts = [], []
    for made in archive.run_times(now - pd.Timedelta(days=TRAIN_DAYS), now - pd.Timedelta("1s")):
        name = f"{made.tz_convert(LONDON):%Y-%m-%d %H:%M}"
        if made not in cache:
            cache[made] = inputs(archive, made)
        if cache[made] is None or len(cache[made]) < agilepredict.MIN_FORECAST_ROWS:
            continue
        forecasts.append({"id": len(forecasts) + 1, "name": name})
        frame = cache[made]
        for needed in NEEDED:
            frame = frame.dropna(subset=needed) if frame[needed].notna().any() else frame
        start, end = next_day(made)
        data.append(frame.assign(forecast_id=len(forecasts), learnt=(frame.index >= start) & (frame.index < end)).rename_axis("date_time").reset_index())
    if not data:
        return None, None
    data = pd.concat(data, ignore_index=True)
    learnt = data.pop("learnt")
    if SHAPE:
        # Only within the 24 hours that are learnt from, as for the second set.
        data = data.join(shape.add(data[learnt], data.loc[learnt, "date_time"], data.loc[learnt, "forecast_id"]).filter(shape.COLUMNS))
    return data, pd.DataFrame(forecasts)


def daily_forecasts(archive, now, cache=None):
    """As `past_forecasts`, for the second set of models: of all the past up to LONG_DAYS, only what is learnt from.

    That is one forecast a day, the one nearest 16:15, and of it the 24 hours from 22:00. AgilePredict chooses them in the
    same way, but only after it has put together the inputs of every run, for which two years are too many.
    """
    cache = {} if cache is None else cache
    chosen = {}
    for made in archive.run_times(now - pd.Timedelta(days=LONG_DAYS), now - pd.Timedelta("1s")):
        local = made.tz_convert(LONDON).tz_localize(None)
        away = abs(local - local.normalize() - pd.Timedelta("16h15min"))
        if agilepredict.is_scheduled_forecast_name(f"{local:%Y-%m-%d %H:%M}") and (local.normalize() not in chosen or away < chosen[local.normalize()][0]):
            chosen[local.normalize()] = away, made
    data, forecasts = [], []
    for _, made in chosen.values():
        if (made, "next day") not in cache:
            frame = cache[made] if made in cache else inputs(archive, made)
            start, end = next_day(made)
            cache[made, "next day"] = None if frame is None else frame[(frame.index >= start) & (frame.index < end)].dropna(subset=NEEDED)
        frame = cache[made, "next day"]
        if frame is None or not len(frame):
            continue
        forecasts.append({"id": len(forecasts) + 1, "name": f"{made.tz_convert(LONDON):%Y-%m-%d %H:%M}"})
        data.append(frame.assign(forecast_id=len(forecasts)).rename_axis("date_time").reset_index())
    if not forecasts:
        return None, None
    data = pd.concat(data, ignore_index=True)
    return shape.add(data, data["date_time"], data["forecast_id"]) if SHAPE else data, pd.DataFrame(forecasts)


# ------------------------------------------------------------ training and predicting


def features_for(frame, data):
    """The model's inputs that each half hour of `frame` can be predicted from, after learning from `data`.

    That is all of them where AgilePredict would make a forecast. It would not without one of NEEDED, nor with an input that
    no past forecast has. The residual loads and the shape of the day are ours, and each is among them only if a past forecast
    has it: an archive without them gives AgilePredict's inputs and no more.
    """
    learnable = data.notna().any()
    there = pd.DataFrame({name: name in TIME or bool(learnable.get(name, False)) for name in agilepredict.FEATURES}, index=frame.index)
    there["gas_ttf"] &= frame["gas_ttf"].notna()
    there["resid_demand"] = frame["bm_wind"].notna() & bool(learnable["bm_wind"])
    for name in ("de_resid", *residual.AREAS):
        if bool(learnable.get(name, False)) and name in frame:
            there[name] = frame[name].notna()
    # It needs no gap of its own in GAPS: a half hour that lacks one of the forecasts it is made of gets a fit without both.
    if set(shape.COLUMNS) <= set(data) and set(shape.NEEDED) <= set(there):
        there = there.assign(**dict.fromkeys(shape.COLUMNS, there[shape.NEEDED].all(axis=1)))
    return there


def fit(data, forecasts, agile, auction, bank_holidays, now, features, daily=(None, None)):
    """AgilePredict's steps, from the tables of past forecasts and prices to the trees. `daily` is what `daily_forecasts` gave, for the second set of models."""
    prices = pd.concat([agile, auction]).rename("day_ahead").to_frame()
    df, ff = agilepredict.build_forecast_frame(data, agilepredict.keep_forecasts(forecasts, now, TRAIN_DAYS), bank_holidays, now)
    ff_train = agilepredict.select_daily_training_forecasts(ff)
    train_X, train_y = agilepredict.build_training_data(df, ff_train, prices, features, TRAIN_DAYS)
    models = agilepredict.fit_day_ahead_ensemble(train_X, train_y, agilepredict.sample_weights(train_y))
    # Without a price of gas to multiply by, the second set could say nothing.
    long = fit_long(*daily, agile, auction, bank_holidays, now, features) if daily[0] is not None and "gas_ttf" in features else None
    return {"models": models, "long": long, "features": features, "examples": len(train_X)}


def long_examples(data, forecasts, agile, auction, bank_holidays, now, features):
    """What the second set of models learns from: the price as a multiple of the price of gas, which makes one of two years ago comparable with today's."""
    prices = pd.concat([agile, auction]).rename("day_ahead").to_frame()
    df, ff = agilepredict.build_forecast_frame(data, forecasts, bank_holidays, now)
    train_X, train_y = agilepredict.build_training_data(df, ff, prices, features, LONG_DAYS)
    return train_X, train_y / train_X["gas_ttf"]


def fit_long(data, forecasts, agile, auction, bank_holidays, now, features):
    """The second set of models."""
    train_X, train_y = long_examples(data, forecasts, agile, auction, bank_holidays, now, features)
    return agilepredict.fit_day_ahead_ensemble(train_X, train_y, agilepredict.sample_weights(train_y), LONG_FOREST)


def train(archive, now, frame, bank_holidays, past=False, cache=None):
    """Learns from the forecasts before `now`. Gives one fit, on every input, if `frame`, the one to predict from, has what AgilePredict needs.

    Half hours of `frame` that lack the wind forecast, the gas price or a residual load get one more fit without it,
    just for them, because the trees would take the gap for a very low figure.
    """
    cache = {} if cache is None else cache
    data, forecasts = past_forecasts(archive, now, cache)
    if data is None:
        raise ValueError("The archive has no past forecasts to learn from")
    agile, auction = known_prices(archive, now, past)
    there = features_for(with_shape(frame, now), data).drop_duplicates()
    sets = sorted(([name for name in there if row[name]] for _, row in there.iterrows()), key=len, reverse=True)
    daily = daily_forecasts(archive, now, cache) if LONG_DAYS else (None, None)
    days = 0 if daily[1] is None else len(daily[1])
    if days < LONG_LEAST:
        daily = None, None
    return [fit(data, forecasts, agile, auction, bank_holidays, now, features, daily) | {"past_days": days} for features in sets]


def why_no_long(fitted):
    """Why this fit does without the second set of models. None if it has it, or if the settings leave it out."""
    if fitted["long"] or not LONG_DAYS:
        return None
    # A bundle of an earlier version does not say how many days there were.
    days = fitted.get("past_days")
    if days is not None and days < LONG_LEAST:
        return f"the archive has forecasts of {days} days, and it needs {LONG_LEAST}"
    return "the forecast has no price of gas" if "gas_ttf" not in fitted["features"] else "the last model was made without it"


def way(trained):
    """In a few words, what `trained` forecasts with. Forecasts made in different ways miss in different ways, so shadow.py doesn't learn from them together."""
    parts = {"years": trained[0]["long"], "residual loads": set(residual.AREAS) & set(trained[0]["features"]), "shape of the day": set(shape.COLUMNS) & set(trained[0]["features"])}
    return ", ".join(["weeks", *(name for name, there in parts.items() if there)])


def predict(trained, frame, bank_holidays, now):
    """The day-ahead price of each half hour of `frame`, before the known prices play a part.

    `by_years` is what the second set of models says alone. It is only for shadow.py.
    Each half hour gets the first fit that it has the needed inputs of, or else the last.
    """
    # AgilePredict's table of past forecasts is in UTC and its latest forecast in London's time, so its weekend begins at
    # another moment in each in summer. This is the latest.
    fc = agilepredict.add_latest_forecast_features(with_shape(frame, now).tz_convert(LONDON), bank_holidays, now).tz_convert("UTC")
    result, left = None, pd.Series(True, index=fc.index)
    for fitted in trained:
        part = fc.copy()
        with warnings.catch_warnings():
            # LightGBM's own.
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            part["day_ahead"] = agilepredict.predict_day_ahead_ensemble(fitted["models"], fc[fitted["features"]])
            part["by_years"] = float("nan")
            if fitted["long"]:
                long = agilepredict.predict_day_ahead_ensemble(fitted["long"], fc[fitted["features"]]) * fc["gas_ttf"]
                part["day_ahead"] = (part["day_ahead"] + long).div(2).where(long.notna(), part["day_ahead"])
                # A bundle of an earlier version does not say how many days there were.
                if (fitted.get("past_days") or 0) >= ALONE_LEAST:
                    part["by_years"] = long
        result = part if result is None else result.where(~left, part)
        gaps = [name for name in GAPS if name in fitted["features"]]
        left &= fc[gaps].isna().any(axis=1)
    return result


def days_ahead(starts, now):
    """How many days in London after `now` each half hour is."""
    return (starts.tz_convert(LONDON).tz_localize(None).normalize() - now.tz_convert(LONDON).tz_localize(None).normalize()).days


def finish(fc, agile, auction, earlier, now):
    """Carries the last miss forward, puts known prices in place of the model's, and adds the band. `earlier` gives what the model said in the last run between two times."""
    prices = pd.concat([agile, auction])
    end = prices.index[-1] + HALF_HOUR
    correction = agilepredict.carry_last_miss(prices, fc.index, earlier(end - pd.Timedelta("72h"), end - pd.Timedelta("40h")))
    fc = fc.copy()
    fc["day_ahead"] += correction
    # Today's prices are known, unless Octopus is late. Nothing measured how far out those after the sixth day are.
    band = pd.DataFrame([BAND[min(max(days, 1), max(BAND))] for days in days_ahead(fc.index, now)], index=fc.index, columns=["below", "above"], dtype=float)
    # Octopus's prices after the auction's, as they are the ones that are charged.
    for known, sides in ((auction, AUCTION_BAND), (agile, AGILE_BAND)):
        known = known.reindex(fc.index).dropna()
        fc.loc[known.index, "day_ahead"] = known
        band.loc[known.index] = sides
    fc["day_ahead_low"], fc["day_ahead_high"] = fc["day_ahead"] - band["below"], fc["day_ahead"] + band["above"]
    return fc


def with_price(fc, price):
    """The forecast `fc` with another `price` in it, and the range around that, as wide as before. The half hours that `price` lacks stay."""
    moved = (price - fc["day_ahead"]).reindex(fc.index).fillna(0.0)
    fc = fc.assign(**{name: fc[name] + moved for name in PRICES})
    # To the last digit.
    fc.loc[price.index, "day_ahead"] = price
    return fc


# ------------------------------------------------------------ the bundle


def versions():
    return {name: importlib.metadata.version(name) for name in LIBRARIES} | {"python": ".".join(platform.python_version_tuple()[:2])}


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _parts(count):
    """The files of a bundle with the fits of `train`, one each. Reading a file takes twice the memory of what is in it, and
    all of them in one took more than the service has when there were five.
    """
    return [f"models.{i}.joblib" for i in range(count)]


def save_bundle(path, trained, now):
    """Writes one file with what `train` gave and a description that says how to check it, in one step."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as work:
        parts = _parts(len(trained))
        for part, fitted in zip(parts, trained):
            joblib.dump(fitted, Path(work) / part, compress=3)
        about = {
            "format": FORMAT,
            "trained_at": now.isoformat(),
            "gas": GAS,
            "train_days": TRAIN_DAYS,
            "long_days": LONG_DAYS if trained[0]["long"] else 0,
            "past_days": trained[0]["past_days"],
            "features": [fitted["features"] for fitted in trained],
            "examples": trained[0]["examples"],
            "versions": versions(),
            "sha256": [_digest(Path(work) / part) for part in parts],
        }
        (Path(work) / "about.json").write_text(json.dumps(about, indent=2))
        partial = Path(work) / "bundle.tar"
        with tarfile.open(partial, "w") as bundle:
            for name in ("about.json", *parts):
                bundle.add(Path(work) / name, name)
        partial.replace(path)


def load_bundle(path):
    """What `train` gave, and when. Nothing is unpacked before it has been checked.

    The checksum finds damage. It is no proof of who made the file, and loading
    one can run code, so only use bundles you trained.
    """
    try:
        with tempfile.TemporaryDirectory() as work, tarfile.open(path) as bundle:
            if "about.json" not in bundle.getnames():
                raise BundleError("The bundle does not say what is in it")
            about = json.load(bundle.extractfile("about.json"))
            if about.get("format") != FORMAT:
                raise BundleError(f"The bundle has format {about.get('format')}, and this program reads {FORMAT}")
            parts = _parts(len(bundle.getnames()) - 1)
            if not parts or sorted(bundle.getnames()) != sorted(["about.json", *parts]):
                raise BundleError("The bundle does not have the files it should")
            bundle.extractall(work, filter="data")
            if [_digest(Path(work) / part) for part in parts] != about.get("sha256"):
                raise BundleError("The models do not match their checksum")
            if about["gas"] != GAS:
                raise BundleError(f"The bundle learnt from gas prices of {about['gas']}, and the setting is {GAS}")
            here = versions()
            different = [f"{name} {made} (here {here.get(name)})" for name, made in about["versions"].items() if here.get(name) != made]
            if different:
                raise BundleError("The bundle was made with " + ", ".join(different))
            return [joblib.load(Path(work) / part) for part in parts], pd.Timestamp(about["trained_at"])
    except (OSError, tarfile.TarError, ValueError, KeyError) as error:
        raise BundleError(f"{path} could not be read: {error}") from error
