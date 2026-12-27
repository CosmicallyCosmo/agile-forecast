"""`update`: fetches the latest inputs, trains, and writes a week of prices for each region."""

import logging

import pandas as pd

from . import agilepredict, continent, model, output, record, sources
from .prices import REGIONS, capped

log = logging.getLogger(__name__)


def _embedded(archive, now):
    archive.add_forecast("embedded", now, sources.embedded_now())


def _near_demand(archive, now):
    archive.add_forecast("near_demand", now, agilepredict.pick_near_demand(sources.near_demand(now)).to_frame())


def _far_demand(archive, now):
    archive.add_forecast("far_demand", now, sources.far_demand_now())


def _capacity(archive, now):
    # A release leaves out the days nearest to it, for which the one before still holds.
    capacity = sources.capacity_since(now - pd.Timedelta("9D")).sort_values("published").drop_duplicates("day", keep="last")
    archive.add_capacity(now, capacity.set_index("day")["capacity"].to_dict())


def fetch_agile(archive, now):
    """The latest prices. `why` asks for them too, as soon as they may be out."""
    archive.add_agile(sources.agile_without_vat(now - pd.Timedelta("9D"), now + pd.Timedelta("2D")))
    agile = archive.agile()
    hidden = agile.index[capped(agile)].difference(archive.uncapped().index)
    if len(hidden):
        archive.add_uncapped(sources.uncapped(hidden))


def _auction(archive, now):
    archive.add_auction(sources.auction_since(now - pd.Timedelta("3D")))


def _yahoo(archive, now):
    price = agilepredict.gas_ttf_at(now, sources.yahoo(now - pd.Timedelta("10D"), now))
    archive.add_gas("yahoo", pd.DataFrame({"day": [f"{now:%Y-%m-%d}"], "known": [now], "price": [price]}))


def _national_gas(archive, now):
    """Only the days that are missing, so most runs ask for nothing. A price is kept as first seen, in case one is revised."""
    last, newest = archive.last_gas_day("national-gas"), (now - sources.NATIONAL_GAS_OUT).normalize()
    first = pd.Timestamp(last, tz="UTC") + pd.Timedelta("1D") if last else now.normalize() - pd.Timedelta("10D")
    if first <= newest:
        archive.add_gas("national-gas", sources.national_gas(first, newest))


def _french_nuclear(archive, now):
    mw = sources.french_nuclear(now - pd.Timedelta("2D"), now)
    archive.add_french_nuclear(pd.DatetimeIndex([now] * len(mw)), mw)


def _availability(archive, now):
    for fuel in sources.FUELS:
        archive.add_availability(now, sources.availability_now(fuel).assign(fuel=fuel))


def _wind(archive, now):
    releases = sources.wind(now - pd.Timedelta("12h"), now)
    archive.add_forecast("wind", now, releases[max(releases)])


def _margin(archive, now):
    releases = sources.margin(now - pd.Timedelta("6h"), now)
    archive.add_forecast("margin", now, releases[max(releases)])


def _weather(archive, now):
    archive.add_forecast("weather", now, sources.weather_now())


def _continental_weather(archive, now):
    """More columns of the release that `_weather` began, in a request of their own so that either can fail alone."""
    archive.add_forecast("weather", now, sources.continental_weather_now())


def _german_load(archive, now):
    """Only the weeks since the last figure there is: mostly one. A figure is kept with the time that it was first seen."""
    last = archive.last_german_residual_load()
    load = sources.german_residual_load(now - pd.Timedelta("14D") if last is None else last)
    archive.add_german_residual_load(pd.DatetimeIndex([now] * len(load)), load)


def _wind_14_days(archive, now):
    archive.add_forecast("wind_14_days", now, sources.wind_14_days_now())


def _wind_day_ahead(archive, now):
    archive.add_forecast("wind_day_ahead", now, sources.wind_day_ahead_now())


NEEDED = {"embedded": _embedded, "near demand": _near_demand, "far demand": _far_demand}
# The model does without these for a while. It has no use for the margin, gas-fired power stations or British
# weather, which AgilePredict also fetches. They are kept for whoever wants to test them.
HELPFUL = {
    "capacity": _capacity,
    "Agile": fetch_agile,
    "auction": _auction,
    "national gas": _national_gas,
    "French nuclear": _french_nuclear,
    "availability": _availability,
    "wind": _wind,
    "margin": _margin,
    "weather": _weather,
    "wind 14 days": _wind_14_days,
    "wind day ahead": _wind_day_ahead,
    "continental weather": _continental_weather,
    "German residual load": _german_load,
}


def fetch_inputs(archive, now):
    """Adds the latest of everything to the archive, where later training finds it as it was today. Gives the names of what failed."""
    for fetch in NEEDED.values():
        fetch(archive, now)
    missing = []
    helpful = HELPFUL | ({"gas": _yahoo} if model.GAS == "yahoo" else {})
    for name, fetch in helpful.items():
        try:
            fetch(archive, now)
        except (sources.SourceError, LookupError, TypeError, ValueError) as error:
            log.warning("without %s: %s", name, error)
            missing.append(name)
    try:
        continent.keep_forecast(archive, now)
    except Exception:
        # Whatever it was, the price model does without this input, as it did before there was one.
        log.exception("Germany's residual load was not forecast")
        missing.append("German forecast")
    return missing


def update(archive, bundle, folder, now=None, retrain=True):
    """Fetches, learns from the last `model.TRAIN_DAYS` days, and predicts. If the training fails, the last bundle is used again."""
    now = now or pd.Timestamp.now(tz="UTC").floor("s")
    holidays = sources.bank_holidays()
    missing = fetch_inputs(archive, now)
    frame = model.inputs(archive, now, missing)
    if frame is None:
        raise sources.SourceError("An input is missing or too old")
    if retrain:
        try:
            model.save_bundle(bundle, model.train(archive, now, frame, holidays), now)
        except Exception:
            # Whatever it was, yesterday's model is better than no forecast. `health` tells of a bundle that gets old.
            log.exception("training failed, so the last model is used")
    trained, trained_at = model.load_bundle(bundle)
    raw = model.predict(trained, frame, holidays, now)
    agile, auction = model.known_prices(archive, now)
    fc = model.finish(raw, agile, auction, archive.output)
    shown = fc[(fc.index >= now) & (fc.index < model.shown_until(now))]
    output.write_forecast(folder, {region: output.region_file(region, now, *(shown[name] for name in model.PRICES)) for region in REGIONS})
    archive.add_output(now, raw["day_ahead"])
    archive.add_run(now, missing)
    if not record.knows_tomorrow(now, agile, auction):
        archive.add_shown(now, shown[model.PRICES])
    try:
        record.update(archive, folder, now)
    except Exception:
        # The forecast is out by now, and that matters more. The next update writes the record too.
        log.exception("the record was not written")
    log.info("wrote %d half hours for %d regions with the model of %s, from %d examples", len(shown), len(REGIONS), trained_at, trained[0]["examples"])
