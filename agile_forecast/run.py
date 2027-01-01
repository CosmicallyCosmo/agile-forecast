"""`update`: fetches the latest inputs, trains, and writes a week of prices for each region."""

import logging
from pathlib import Path

import pandas as pd

from . import agilepredict, chronos, continent, free_hours, model, output, record, residual, shadow, sources
from .archive import GAS_STAND_INS
from .prices import REGIONS, capped

log = logging.getLogger(__name__)

# NESO publishes its capacity every day, and stopped on 22 December 2026. An issue of two days ago is about as far from the
# one of the day as what Elexon's figures give, and an older one is further.
CAPACITY_USABLE = pd.Timedelta("2D")
# What stands for a source that is down or has changed. The run goes on without it.
FAILURES = (sources.SourceError, LookupError, TypeError, ValueError)


def _embedded(archive, now):
    archive.add_forecast("embedded", now, sources.embedded_now())


def _near_demand(archive, now):
    archive.add_forecast("near_demand", now, agilepredict.pick_near_demand(sources.near_demand(now)).to_frame())


def _far_demand(archive, now):
    archive.add_forecast("far_demand", now, sources.far_demand_now())


def _capacity(archive, now):
    """NESO's figures while it publishes them, and Elexon's for the days after its last one. Elexon's for every day once NESO's are old.

    Elexon's lack a part, so NESO's mean of that part over its last issues is added. If NESO gives none, as when its table was empty on
    31 December 2026, the last mean there was is used. If none was kept since NESO's last figures, it is how far those are above
    Elexon's. That is worked out once: again at each run, it would undo whatever Elexon has changed since.
    """
    try:
        issues = sources.capacity_latest()
    except FAILURES as error:
        log.warning("no capacity from NESO: %s", error)
        issues = sources.parse_capacity(pd.DataFrame())
    level = issues["level"].mean() if len(issues) else None
    newest = issues["published"].max() if len(issues) else None
    usable = newest is not None and newest >= f"{now - CAPACITY_USABLE:%Y-%m-%d}"
    # A release leaves out the days nearest to it, for which the one before still holds.
    recent = issues[issues["published"] >= f"{now - pd.Timedelta('9D'):%Y-%m-%d}"] if usable else issues[:0]
    neso = recent.sort_values("published").drop_duplicates("day", keep="last").set_index("day")["capacity"]
    archive.add_capacity(now, neso.to_dict())
    if not usable:
        log.warning("capacity from Elexon, as NESO's newest is of %s", newest)
    try:
        elexon = sources.elexon_capacity(now)
        if level is None:
            level = archive.last_capacity_level(since=archive.last_nesos_capacity(now))
        if level is None:
            above = (archive.nesos_capacity_as_of(now) - elexon).dropna()
            level = above.mean() if len(above) else archive.last_capacity_level()
        if level is None:
            raise sources.SourceError("NESO's part of the capacity was never known")
        rest = elexon + level
        archive.add_elexon_capacity(now, rest[~rest.index.isin(neso.index)].to_dict(), level)
    except FAILURES as error:
        if not usable:
            raise
        log.warning("no capacity from Elexon for the days after NESO's: %s", error)


def fetch_agile(archive, now):
    """The latest prices. `why` asks for them too, as soon as they may be out."""
    archive.add_agile(sources.agile_without_vat(now - pd.Timedelta("9D"), now + pd.Timedelta("2D")))
    agile = archive.agile()
    hidden = agile.index[capped(agile)].difference(archive.uncapped().index)
    if len(hidden):
        archive.add_uncapped(sources.uncapped(hidden))


def _auction(archive, now):
    """From the last price that is held, if that is longer ago than usual, so that a time without NESO leaves no gap."""
    held = archive.auction()
    since = min(now - pd.Timedelta("3D"), held.index[-1]) if len(held) else now - pd.Timedelta("3D")
    archive.add_auction(sources.auction_since(since))


def _yahoo(archive, now):
    price = agilepredict.gas_ttf_at(now, sources.yahoo(now - pd.Timedelta("10D"), now))
    archive.add_gas("yahoo", pd.DataFrame({"day": [f"{now:%Y-%m-%d}"], "known": [now], "price": [price]}))


def _national_gas(archive, now):
    """Only the days that are missing, so most runs ask for nothing. A price is kept as first seen, in case one is revised."""
    last, newest = archive.last_gas_day("national-gas"), (now - sources.NATIONAL_GAS_OUT).normalize()
    first = pd.Timestamp(last, tz="UTC") + pd.Timedelta("1D") if last else now.normalize() - pd.Timedelta("10D")
    if first <= newest:
        archive.add_gas("national-gas", sources.national_gas(first, newest))


def _national_gas_so_far(archive, now):
    """What stands in for yesterday's price of gas until that is out, for the runs of 11:15 and 11:40. Asked for once, and not if the price is there.

    It is kept with the time of this run, so what earlier runs had stays as it was.
    """
    day = (now - sources.GAS_SO_FAR_OUT).normalize()
    if (archive.gas_day_as_of("national-gas", now) or "") < f"{day:%Y-%m-%d}":
        price = sources.national_gas_so_far(day)
        archive.add_gas(GAS_STAND_INS["national-gas"], pd.DataFrame({"day": [f"{day:%Y-%m-%d}"], "known": [now], "price": [price]}))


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


def _residual_load(area, fetch):
    """From the last figure there is. It keeps the time that each was first seen. A longer gap than 4 weeks is for `backfill-residual`."""

    def add(archive, now):
        last = archive.last_residual_load(area)
        since = now - pd.Timedelta("27D")
        load = fetch(since if last is None else max(last, since), now)
        archive.add_residual_load(area, pd.DatetimeIndex([now] * len(load)), load)

    return add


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
RESIDUAL = {
    "French residual load": _residual_load("fr", lambda *span: sources.french_residual_load(*span)),
    "British residual load": _residual_load("gb", lambda *span: sources.british_residual_load(*span)),
}


def _residual_forecast(archive, now, holidays):
    weather = sources.place_weather_now()
    archive.add_place_weather(now, weather[weather.index <= now])
    residual.keep_forecast(archive, now, weather[weather.index >= now.floor("30min") - pd.Timedelta("1h")], holidays)


def fetch_inputs(archive, now, holidays):
    """Adds the latest of everything to the archive, where later training finds it as it was today. Gives the names of what failed."""
    for fetch in NEEDED.values():
        fetch(archive, now)
    missing = []
    helpful = HELPFUL | (RESIDUAL if model.RESIDUAL else {}) | ({"gas": _yahoo} if model.GAS == "yahoo" else {"yesterday's gas": _national_gas_so_far})
    for name, fetch in helpful.items():
        try:
            fetch(archive, now)
        except FAILURES as error:
            log.warning("without %s: %s", name, error)
            missing.append(name)
    try:
        continent.keep_forecast(archive, now)
    except Exception:
        # Whatever it was, the price model does without this input, as it did before there was one.
        log.exception("Germany's residual load was not forecast")
        missing.append("German forecast")
    if model.RESIDUAL:
        try:
            _residual_forecast(archive, now, holidays)
        except Exception as error:
            # The last run's stands in, and after 12 hours the price model does without.
            log.warning("without a new forecast of the residual loads: %s", error, exc_info=not isinstance(error, FAILURES))
            missing.append("residual forecast")
    return missing


def keep(archive):
    """Adds to the archive what NESO publishes and nobody keeps, for tests to come. It runs once the forecast, which uses none of it, is out. It never fails.

    NESO writes each table about once a day. So each run asks when that was, and reads a table only if it is newer than what is held.
    """
    for table, (resource, parse) in sources.KEPT.items():
        try:
            held, changed = archive.last_kept(table), sources.neso_changed(resource, tries=1, timeout=10)
            if held is not None and changed <= held:
                continue
            figures = parse(sources.neso_table(resource, tries=1, timeout=10))
            log.info("kept %d new figures of %s", archive.add_kept(table, pd.Timestamp.now(tz="UTC").floor("s"), figures), table)
        except Exception as error:
            log.warning("nothing kept of %s: %r", table, error)


def gaps(archive, now, missing):
    """What the forecast of `now` had to do without, for the site to tell: each with when a run last had it, and whose figures stand in for it."""
    found = [{"input": name, "last": archive.last_run_with(name, now), "instead": None} for name in missing]
    last = archive.last_nesos_capacity(now)
    if "capacity" not in missing and last != int(now.timestamp()):
        found.append({"input": "capacity", "last": last, "instead": "Elexon"})
    # A source can answer with nothing new for days, and the model leaves out a price that old.
    gas = archive.gas_as_of("national-gas", now)
    if model.GAS == "national-gas" and "national gas" not in missing and gas and now.timestamp() - gas[1] > model.GAS_USABLE.total_seconds():
        found.append({"input": "national gas", "last": int(gas[1]), "instead": None})
    return found


def _bank_holidays(archive):
    """GOV.UK's list, or the last that it gave. Without either there is no forecast, as the models would learn those days wrong."""
    try:
        days = sources.bank_holidays()
        if not days:
            raise sources.SourceError("GOV.UK's list has no bank holidays")
    except FAILURES as error:
        days = archive.bank_holidays()
        if not days:
            raise
        log.warning("the bank holidays are the last that GOV.UK gave, up to %s: %s", days[-1], error)
        return days
    archive.replace_bank_holidays(days)
    return days


def update(archive, bundle, folder, now=None, retrain=True, once_out=lambda: None):
    """Fetches, learns from the past, and predicts, with Chronos if that is switched on. Then come the methods that are kept and not shown.

    `once_out` is called between the two, or when the forecast failed: what it does is safe if the service is killed in the
    minutes that those methods can take.
    """
    now = now or pd.Timestamp.now(tz="UTC").floor("s")
    try:
        raw, fc, mixed, trained, trained_at, holidays, cache = _forecast(archive, bundle, folder, now, retrain)
    finally:
        once_out()
    if not shadow.ON:
        return
    if chronos.SHOWN:
        try:
            # The trees were given up for Chronos. It has spoken by now, or failed, and is not asked again. What they took
            # is still held if it was left out, and that and the trees once more is more than the service has.
            chronos.give_back()
            shadow.update(archive, now, raw, fc, model.load_bundle(bundle)[0], trained_at, holidays, cache, mixed)
        except Exception:
            log.exception("the shadow methods were not kept")
        return
    shadow.update(archive, now, raw, fc, trained, trained_at, holidays, cache)
    way = model.way(trained)
    # The trees take memory that Chronos needs.
    del trained
    chronos.update(archive, now, raw, fc, way, holidays, cache)


def _files(shown, now, auction, without=None):
    settled = output.settled_until(shown.index, auction)
    return {region: output.region_file(region, now, *(shown[name] for name in model.PRICES), settled, without) for region in REGIONS}


def _shown(fc, now):
    """The part of a forecast that the site is given."""
    return fc[(fc.index >= now) & (fc.index < model.shown_until(now))]


def _with_chronos(archive, bundle, now, raw, fc, holidays, cache, auction):
    """The forecast with Chronos in it, or None if that is not to be had or not fit to be shown."""
    mixed = chronos.shown(archive, now, raw, fc, holidays, cache, Path(bundle).with_name("chronos-at-work"))
    if mixed is None:
        return None
    try:
        output.check(_files(_shown(mixed, now), now, auction))
    except output.OutputError as error:
        log.warning("the forecast is without Chronos-3: %s", error)
        return None
    return mixed


def _forecast(archive, bundle, folder, now, retrain):
    """Writes the forecast, and gives what the methods that are not shown go by. If the training fails, the last bundle is used again."""
    holidays = _bank_holidays(archive)
    missing = fetch_inputs(archive, now, holidays)
    frame = model.inputs(archive, now, missing)
    if frame is None:
        raise sources.SourceError("An input is missing or too old")
    cache = {}
    if retrain:
        try:
            model.save_bundle(bundle, model.train(archive, now, frame, holidays, cache=cache), now)
        except Exception:
            # Whatever it was, yesterday's model is better than no forecast. `health` tells of a bundle that gets old.
            log.exception("training failed, so the last model is used")
    trained, trained_at = model.load_bundle(bundle)
    left_out = model.why_no_long(trained[0])
    if left_out:
        log.warning("the models that learn from years are left out, so the forecast is of the last weeks' alone: %s", left_out)
    agile, auction = model.known_prices(archive, now)
    raw = model.predict(trained, frame, holidays, now)
    base = fc = model.finish(raw, agile, auction, archive.output, now)
    way, examples, mixed = model.way(trained), trained[0]["examples"], None
    try:
        # Of the inputs alone. Chronos-3 is none, so a forecast that lacks it is the same file as ever.
        without = gaps(archive, now, missing)
    except Exception:
        # The forecast matters more. The site then says nothing of what it was made without.
        log.exception("what the forecast was made without is not told")
        without = None
    if chronos.SHOWN:
        # Both don't fit in the memory that the service has. The bundle has the trees too.
        trained = None
        mixed = _with_chronos(archive, bundle, now, raw, fc, holidays, cache, auction)
        if mixed is None:
            # So `health` and the summary's email say so too.
            missing.append("Chronos-3")
        else:
            fc, way = mixed, way + shadow.WITH_CHRONOS
    if shadow.MAP_SHOWN:
        fc = shadow.with_map(archive, now, fc, way)
    shown = _shown(fc, now)
    output.write_forecast(folder, _files(shown, now, auction, without))
    archive.add_output(now, raw["day_ahead"])
    archive.add_run(now, missing)
    archive.add_way(now, way)
    if not record.knows_tomorrow(now, agile, auction):
        archive.add_shown(now, shown[model.PRICES])
    else:
        if record.after_auction(now, agile, auction):
            archive.add_shown(now, shown.loc[shown.index.intersection(record.half_hours(record.tomorrow(now))), model.PRICES], "after_auction")
        if shadow.ON:
            # For `shadow-score` alone, which has the first run after the auction by itself, and all the days of it.
            archive.add_shadow("live", now, shown["day_ahead"].rename("value").to_frame())
    if mixed is not None and shadow.ON:
        archive.add_shadow("without_chronos", now, base.loc[chronos.covers(base.index, now, agile, auction), "day_ahead"].rename("value").to_frame().round(3))
    try:
        record.update(archive, folder, now)
    except Exception:
        # The forecast is out by now, and that matters more. The next update writes the record too.
        log.exception("the record was not written")
    try:
        free_hours.update(archive, folder, now, holidays)
    except Exception:
        # The last file stays, and the site hides one that gets old.
        log.exception("the chance of free hours was not written")
    log.info("wrote %d half hours for %d regions with the model of %s, from %d examples", len(shown), len(REGIONS), trained_at, examples)
    return raw, base, mixed, trained, trained_at, holidays, cache
