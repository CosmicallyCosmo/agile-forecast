"""What the forecast is with a third model in it, one that learnt from other people's time series: kept beside the site's, or shown.

The model is Amazon's Chronos-3, in chronos_model.py: its size tiny or small, whichever the file of weights is of. Unlike the
others it is never trained here. It reads the last year of prices, each as a multiple of the price of gas, with ten inputs of the
forecast beside them, and goes on from there by what the inputs are forecast to be. The mean of that and the site's forecast did
better on average 1 to 3 days ahead: see README.md.

It is part of the quiet record of shadow.py, and its last and heaviest: it needs its weights, a file that the code does not have.
Without that file, or with another in its place, it waits, and all the rest goes on. With AGILE_SHOW_CHRONOS=1 the site is given
`with_chronos_small` itself instead: `shown` makes it before the files are written. In the archive's table `shadow`, where the names
of tiny have `tiny` for `small`, so that nothing of one size is taken for the other's:

- `chronos_small_alone`: what the model says of the next six days.
- `with_chronos_small`: the forecast with it, up to 6 days ahead: from the next day on in a run that knows none of its prices yet, and else
  from the day after. Those from 4 days on are only to be watched, as with tiny they did worse at low prices.
- `with_chronos_small_map`: what `map` of shadow.py would make of that, 2 and 3 days ahead, learnt from what `with_chronos_small` said before.
"""

import ctypes
import gc
import logging
import os
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import agilepredict, chronos_model, model, record, shadow
from .prices import LONDON

log = logging.getLogger(__name__)
# On the server this is in the folder of the archive, where `update` runs.
WEIGHTS = Path(os.environ.get("AGILE_CHRONOS", "chronos-3.safetensors"))
# Small takes about a minute of a fast core to itself, and three of one that is shared. The files are out by then, and the whole run has 15 minutes.
LIMIT_S = 240
DAYS = 365
# It was tested with a year of the past. With fewer days than this in the archive it waits.
LEAST = 330
# Whether the site is given the forecast with Chronos in it, that of the size small alone.
SHOWN = os.environ.get("AGILE_SHOW_CHRONOS", "0") == "1"
# After it was killed, how long the site's forecast is made without it.
REST_S = 24 * 3600
INPUTS = ("solar", "resid_demand", "demand", "de_resid", "eu_wind_cf", "gas_ttf", "dispatchable_capacity", "off", "sin", "cos")


class Waits(Exception):
    """Why there is nothing to say."""


def load():
    if not WEIGHTS.exists():
        raise Waits(f"there is no file {WEIGHTS}")
    try:
        return chronos_model.Chronos(*chronos_model.read_weights(WEIGHTS))
    except chronos_model.WeightsError as error:
        raise Waits(str(error)) from error


def tables(data, forecasts, prices, raw, bank_holidays, now):
    """What the model reads: the past and the days ahead, each with a row for the price over that of gas and one for each input, and the half hours ahead.

    `data` and `forecasts` are of `model.daily_forecasts`, and `raw` of `model.predict`. The past ends with the last price
    that there is, which can be the hourly auction's.
    """
    if data is None:
        raise Waits("the archive has no past forecasts")
    past, _ = agilepredict.build_forecast_frame(data, forecasts, bank_holidays, now)
    # A past day has the inputs that were forecast the day before it, and tomorrow has today's.
    tomorrow = (now.tz_convert(LONDON).normalize() + pd.DateOffset(days=1)).tz_convert("UTC")
    end = (now.tz_convert(LONDON).normalize() + pd.DateOffset(days=record.AHEAD[-1] + 1)).tz_convert("UTC")
    ahead = raw[(raw.index >= tomorrow) & (raw.index < end)]
    table = pd.concat([past, ahead])
    table = table[~table.index.duplicated(keep="last")].sort_index()
    known = table.index[table.index.isin(prices.index)]
    if not len(known) or not len(ahead):
        raise Waits("there are no prices of the past, or no days ahead")
    last = known[-1]
    index = pd.date_range(last - pd.Timedelta(days=DAYS), ahead.index[-1], freq=model.HALF_HOUR)
    days = (known >= index[0]).sum() / 48
    if days < LEAST:
        raise Waits(f"it has the forecasts of {days:.0f} days, and it needs {LEAST}")
    local = index.tz_convert(LONDON)
    turn = 2 * np.pi * (local.hour + local.minute / 60) / 24
    table = table.reindex(index)
    table = table.assign(off=np.maximum(local.day_of_week >= 5, table["bank_holiday"].fillna(0)), sin=np.sin(turn), cos=np.cos(turn))
    price = prices.reindex(index).where(index <= last) / table["gas_ttf"]
    inputs = [table[name] for name in INPUTS if table.loc[:last, name].notna().any()]
    rows = np.array([price, *inputs], dtype=np.float32)
    split = index.get_loc(last) + 1
    return rows[:, :split], rows[:, split:], index[split:]


def alone(network, data, prices, raw, bank_holidays, now):
    """The price that Chronos says for each half hour after the last known one, up to six days ahead. `data` is what `model.daily_forecasts` gave."""
    past, future, starts = tables(*data, prices, raw, bank_holidays, now)
    with threadpool_limits(1):
        said = pd.Series(network.quantiles(past, future).mean(axis=0), index=starts, dtype=float) * raw["gas_ttf"].reindex(starts)
    if not said.notna().any():
        raise Waits("there is no price of gas")
    return said.dropna()


def covers(starts, now, *known):
    """Which half hours of the forecast of `now` Chronos has a say in: those 2 to 6 days ahead, and those of the next day unless a price of it is out in one of `known`."""
    ahead = model.days_ahead(starts, now)
    return (ahead >= (2 if record.knows_tomorrow(now, *known) else 1)) & (ahead <= record.AHEAD[-1])


def mix(raw, fc, said, prices, before, usual, now):
    """The forecast with Chronos in it, where it has a say.

    `raw` is what the other models said and `fc` the forecast made of it, `said` what Chronos said, and `before` the mean of the
    two in the run that the last miss is measured on, or None.
    """
    miss = fc["day_ahead"] - raw["day_ahead"]
    if before is not None:
        end = prices.index[-1] + model.HALF_HOUR
        if before[(before.index >= end - pd.Timedelta("3h")) & (before.index < end)].notna().sum() == 6:
            miss = agilepredict.carry_last_miss(prices, fc.index, before.dropna())
    price = ((raw["day_ahead"] + said.reindex(raw.index)) / 2 + miss).dropna()
    ahead = model.days_ahead(price.index, now)
    # Where that is low so far ahead, the site's forecast did better.
    price = price.where((ahead < 4) | (price >= shadow.CHEAP * usual), fc["day_ahead"].reindex(price.index))
    price = price[covers(price.index, now, prices)]
    # Tomorrow is of one kind as a whole.
    whole = record.half_hours(record.tomorrow(now)).isin(price.index).all()
    return price if whole else price[model.days_ahead(price.index, now) != 1]


def update(archive, now, raw, fc, way, bank_holidays, cache, past=False):
    """Keeps what the forecast of `now` would be with Chronos in it. It never fails, and takes LIMIT_S seconds at most.

    `raw` is what the model said, `fc` the forecast made from it, `way` how, and `cache` what `train` read. It empties that, to
    have the memory. `past` leaves out prices that were not out at `now`, for a test on the past.
    """
    began = time.monotonic()
    try:
        with shadow.time_limit(LIMIT_S):
            method, price, agile, usual = _mixed(archive, now, raw, fc, bank_holidays, cache, past)
            archive.add_shadow(method, now, price.rename("value").to_frame().round(3))
            log.info("the shadow method %s %s", method, _took(began))
            ahead = pd.DataFrame({"price": price, "ahead": model.days_ahead(price.index, now), "usual": usual})
            shadow.keep(archive, f"{method}_map", now, lambda: shadow.mapped(archive, method, shadow.past_forecasts(archive, now, agile, way), ahead))
    except Waits as why:
        log.info("the shadow method chronos waits: %s", why)
    except shadow.TooLong:
        log.warning("the shadow method chronos was stopped after %d seconds", LIMIT_S)
    except Exception:
        log.exception("the shadow method chronos failed")


def shown(archive, now, raw, fc, bank_holidays, cache, mark, past=False):
    """The forecast `fc` with `with_chronos_small` in it, for the site. None if the site has to do without: the log says why. It never fails, and takes LIMIT_S seconds at most.

    `mark` is a file that is there while this runs. If the service is killed meanwhile, for its memory or its time, it stays. The
    run after that finds it and goes without Chronos, as do all until REST_S later. So at worst one forecast a day is late, and not each.
    """
    began = time.monotonic()
    try:
        if mark.exists() and time.time() - mark.stat().st_mtime < REST_S:
            raise Waits(f"it was killed at work less than {REST_S / 3600:.0f} hours ago. Delete {mark} to have it back at once")
        mark.touch()
        try:
            with shadow.time_limit(LIMIT_S):
                # The quiet methods want what is in the cache after this.
                price = _mixed(archive, now, raw, fc, bank_holidays, dict(cache), past, sizes=("small",))[1]
        finally:
            mark.unlink(missing_ok=True)
        price = price.round(3)
        if price.empty:
            raise Waits("it says nothing of the days that the forecast has")
        # In pounds per MWh. Octopus's cap hides one that is far too high from the check of the files.
        if not price.between(-500, 1000).all():
            raise Waits("it says a price beyond belief")
        fc = model.with_price(fc, price)
        log.info("Chronos-3 is in the forecast, and %s", _took(began))
        return fc
    except Waits as why:
        log.warning("the forecast is without Chronos-3: %s", why)
    except shadow.TooLong:
        log.warning("the forecast is without Chronos-3, which was stopped after %d seconds", LIMIT_S)
    except Exception:
        log.exception("the forecast is without Chronos-3, which failed")
    return None


def _mixed(archive, now, raw, fc, bank_holidays, cache, past, sizes=tuple(shadow.CHRONOS)):
    """The method that there is a file for, its price for each half hour that it has a say in, Agile's known prices and the usual one. Keeps what Chronos says alone, which the next runs need for their last miss."""
    # What the trees took, before the weights are read, and what the tables took, before the network runs.
    give_back()
    network = load()
    if network.size not in sizes:
        raise Waits(f"the weights are of the size {network.size}, which the site is not given")
    method = shadow.CHRONOS[network.size]
    agile, auction = model.known_prices(archive, now, past)
    prices, usual = pd.concat([agile, auction]), shadow.usual_price(agile, now)
    data = model.daily_forecasts(archive, now, cache)
    cache.clear()
    give_back()
    said = alone(network, data, prices, raw, bank_holidays, now)
    archive.add_shadow(_alone(network.size), now, said.rename("value").to_frame().round(3))
    return method, mix(raw, fc, said, prices, _before(archive, prices, network.size), usual, now), agile, usual


def _took(began):
    return f"took {time.monotonic() - began:.0f} seconds, and the most memory of the whole update was {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB"


def give_back():
    """Has the C library give the memory of what is gone back to the system. It keeps that of many small pieces, like the trees, and Chronos needs large ones."""
    gc.collect()
    trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
    if trim:
        trim(0)


def remade(archive, forecasts, now, usual):
    """Which method of shadow.CHRONOS there is, and what it would have said at a moment of the past, by what was known then. None if it waits. `forecasts` is a `score.Remade`.

    The model learnt from nothing after 15 January 2025, by its makers' word, so an earlier moment is no test of it.
    """
    prices = pd.concat(model.known_prices(archive, now, past=True))
    end = prices.index[-1] + model.HALF_HOUR
    try:
        network = load()
        ask = lambda made, prices: alone(network, model.daily_forecasts(archive, made, forecasts.cache), prices, forecasts.model(made), forecasts.bank_holidays, made)
        said, before = ask(now, prices), None
        for made in reversed(archive.run_times(end - pd.Timedelta("72h"), end - pd.Timedelta("40h"))):
            if forecasts.model(made) is not None:
                before = (forecasts.model(made)["day_ahead"] + ask(made, pd.concat(model.known_prices(archive, made, past=True)))) / 2
                break
    except Waits as why:
        log.info("nothing of chronos: %s", why)
        return None
    return shadow.CHRONOS[network.size], mix(forecasts.model(now), forecasts.shown(now), said, prices, before, usual, now)


def _alone(size):
    """Under what name the archive has what a size says by itself."""
    return f"chronos_{size}_alone"


def _before(archive, prices, size):
    """The mean of what the models and Chronos said in the run that `model.finish` measures the last miss on. None if there was no Chronos in that."""
    end = prices.index[-1] + model.HALF_HOUR
    made = archive.output_run(end - pd.Timedelta("72h"), end - pd.Timedelta("40h"))
    if made is None:
        return None
    said = archive.shadow(_alone(size), made)["value"]
    return (archive.output(made, made) + said) / 2 if len(said) else None
