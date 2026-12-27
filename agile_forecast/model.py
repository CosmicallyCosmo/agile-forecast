"""The inputs of each forecast, the training on them, and the bundle a model travels in.

`train` writes a bundle and `predict` reads one, so another model can take this
one's place. What happens in between is AgilePredict's: see agilepredict.py.
It has one input more than AgilePredict, where the archive has it: see continent.py.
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

from . import agilepredict, continent
from .prices import LONDON, day_ahead_from_agile

# The inputs worked out from the time alone.
TIME = ("peak", "time", "days_ago", "weekend", "bank_holiday")
HALF_HOUR = pd.Timedelta("30min")
# As many days as AgilePredict predicts, from the day of the update.
HORIZON = pd.Timedelta("14D")
# The site shows 7 days, from the one it is looked at in. That can be the day after the update, so it takes one more.
SHOWN_DAYS = 8
# AgilePredict makes no forecast for a half hour without these. It lets the trees see a gap in the others.
NEEDED = ("bm_wind", "gas_ttf")
# The inputs that a half hour without one is not predicted from: the trees would take the gap for a very low figure.
GAPS = ("resid_demand", "gas_ttf", "de_resid")
# Where the price of gas comes from: `yahoo`, which AgilePredict uses, or `national-gas`. A model learns from only one.
GAS = os.environ.get("AGILE_GAS", "national-gas")
if GAS not in ("yahoo", "national-gas"):
    raise SystemExit(f"AGILE_GAS is {GAS}, which is neither yahoo nor national-gas")
# How many days of past forecasts to learn from. AgilePredict takes 60. A year has more of the rare days: when 2026 was
# forecast again day by day, it called 31% of the half hours at 0p or less a day ahead, and 60 days 13%.
TRAIN_DAYS = int(os.environ.get("AGILE_TRAIN_DAYS", agilepredict.MAX_DAYS))
if TRAIN_DAYS < 1:
    raise SystemExit(f"AGILE_TRAIN_DAYS is {TRAIN_DAYS}, and has to be at least 1")
# How long a price of gas can stand in for the next. It covers a long weekend.
GAS_USABLE = pd.Timedelta("6D")
PRICES = ["day_ahead", "day_ahead_low", "day_ahead_high"]
FORMAT = 5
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
    return frame.dropna(subset=["solar", "emb_wind", "demand"])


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
        data.append(frame.assign(forecast_id=len(forecasts)).rename_axis("date_time").reset_index())
    if not data:
        return None, None
    return pd.concat(data, ignore_index=True), pd.DataFrame(forecasts)


# ------------------------------------------------------------ training and predicting


def features_for(frame, data):
    """The model's inputs that each half hour of `frame` can be predicted from, after learning from `data`.

    That is all of them where AgilePredict would make a forecast. It would not without one of NEEDED, nor with an input that
    no past forecast has. Germany's residual load is ours, and is among them only if a past forecast has it: an archive
    without it gives AgilePredict's inputs and no more.
    """
    learnable = data.notna().any()
    there = pd.DataFrame({name: name in TIME or bool(learnable.get(name, False)) for name in agilepredict.FEATURES}, index=frame.index)
    there["gas_ttf"] &= frame["gas_ttf"].notna()
    there["resid_demand"] = frame["bm_wind"].notna() & bool(learnable["bm_wind"])
    if bool(learnable.get("de_resid", False)) and "de_resid" in frame:
        there["de_resid"] = frame["de_resid"].notna()
    return there


def fit(data, forecasts, agile, auction, bank_holidays, now, features):
    """AgilePredict's steps, from the tables of past forecasts and prices to the trees and what the band is made from."""
    prices = pd.concat([agile, auction]).rename("day_ahead").to_frame()
    df, ff = agilepredict.build_forecast_frame(data, agilepredict.keep_forecasts(forecasts, now, TRAIN_DAYS), bank_holidays, now)
    ff_train = agilepredict.select_daily_training_forecasts(ff)
    train_X, train_y = agilepredict.build_training_data(df, ff_train, prices, features, TRAIN_DAYS)
    models = agilepredict.fit_day_ahead_ensemble(train_X, train_y, agilepredict.sample_weights(train_y))
    test_X, test_y = agilepredict.build_holdout_data(df, ff_train, prices, TRAIN_DAYS)
    quantiles = agilepredict.compute_horizon_quantiles(agilepredict.holdout_results(models, test_X, test_y, features)) if len(test_X) > 10 else None
    return {"models": models, "features": features, "quantiles": quantiles, "examples": len(train_X)}


def train(archive, now, frame, bank_holidays, past=False, cache=None):
    """Learns from the forecasts before `now`. Gives one fit, on every input, if `frame`, the one to predict from, has what AgilePredict needs.

    Half hours of `frame` that lack the wind forecast, the gas price or Germany's residual load get one more fit without it,
    just for them, because the trees would take the gap for a very low figure.
    """
    data, forecasts = past_forecasts(archive, now, cache)
    if data is None:
        raise ValueError("The archive has no past forecasts to learn from")
    agile, auction = known_prices(archive, now, past)
    there = features_for(frame, data).drop_duplicates()
    sets = sorted(([name for name in there if row[name]] for _, row in there.iterrows()), key=len, reverse=True)
    return [fit(data, forecasts, agile, auction, bank_holidays, now, features) for features in sets]


def predict(trained, frame, bank_holidays, now):
    """The day-ahead price of each half hour of `frame`, with the band, before the known prices play a part.

    Each half hour gets the first fit that it has the needed inputs of, or else the last.
    """
    # AgilePredict's table of past forecasts is in UTC and its latest forecast in London's time, so its weekend begins at
    # another moment in each in summer. This is the latest.
    fc = agilepredict.add_latest_forecast_features(frame.tz_convert(LONDON), bank_holidays, now).tz_convert("UTC")
    result, left = None, pd.Series(True, index=fc.index)
    for fitted in trained:
        part = fc.copy()
        with warnings.catch_warnings():
            # LightGBM's own.
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            part["day_ahead"] = agilepredict.predict_day_ahead_ensemble(fitted["models"], fc[fitted["features"]])
        part = agilepredict.add_intervals(part, fitted["quantiles"])
        result = part if result is None else result.where(~left, part)
        gaps = [name for name in GAPS if name in fitted["features"]]
        left &= fc[gaps].isna().any(axis=1)
    return result


def finish(fc, agile, auction, earlier):
    """Carries the last miss forward and puts known prices in place of the model's. `earlier` gives what the model said in the last run between two times."""
    prices = pd.concat([agile, auction])
    end = prices.index[-1] + HALF_HOUR
    correction = agilepredict.carry_last_miss(prices, fc.index, earlier(end - pd.Timedelta("72h"), end - pd.Timedelta("40h")))
    fc = fc.copy()
    for name in PRICES:
        fc[name] += correction
    return agilepredict.add_known_prices(fc, agile, auction)


# ------------------------------------------------------------ the bundle


def versions():
    return {name: importlib.metadata.version(name) for name in LIBRARIES} | {"python": ".".join(platform.python_version_tuple()[:2])}


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_bundle(path, trained, now):
    """Writes one file with what `train` gave and a description that says how to check it, in one step."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as work:
        models_file = Path(work) / "models.joblib"
        joblib.dump(trained, models_file, compress=3)
        about = {
            "format": FORMAT,
            "trained_at": now.isoformat(),
            "gas": GAS,
            "train_days": TRAIN_DAYS,
            "features": [fitted["features"] for fitted in trained],
            "examples": trained[0]["examples"],
            "versions": versions(),
            "sha256": _digest(models_file),
        }
        (Path(work) / "about.json").write_text(json.dumps(about, indent=2))
        partial = Path(work) / "bundle.tar"
        with tarfile.open(partial, "w") as bundle:
            bundle.add(Path(work) / "about.json", "about.json")
            bundle.add(models_file, "models.joblib")
        partial.replace(path)


def load_bundle(path):
    """What `train` gave, and when. Nothing is unpacked before it has been checked.

    The checksum finds damage. It is no proof of who made the file, and loading
    one can run code, so only use bundles you trained.
    """
    try:
        with tempfile.TemporaryDirectory() as work, tarfile.open(path) as bundle:
            if sorted(bundle.getnames()) != ["about.json", "models.joblib"]:
                raise BundleError("The bundle does not have the two files it should")
            bundle.extractall(work, filter="data")
            about = json.loads((Path(work) / "about.json").read_text())
            if about.get("format") != FORMAT:
                raise BundleError(f"The bundle has format {about.get('format')}, and this program reads {FORMAT}")
            if _digest(Path(work) / "models.joblib") != about.get("sha256"):
                raise BundleError("The models do not match their checksum")
            if about["gas"] != GAS:
                raise BundleError(f"The bundle learnt from gas prices of {about['gas']}, and the setting is {GAS}")
            here = versions()
            different = [f"{name} {made} (here {here.get(name)})" for name, made in about["versions"].items() if here.get(name) != made]
            if different:
                raise BundleError("The bundle was made with " + ", ".join(different))
            return joblib.load(Path(work) / "models.joblib"), pd.Timestamp(about["trained_at"])
    except (OSError, tarfile.TarError, ValueError, KeyError) as error:
        raise BundleError(f"{path} could not be read: {error}") from error
