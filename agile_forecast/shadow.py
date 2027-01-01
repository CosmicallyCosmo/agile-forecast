"""What some methods that are not proven yet would have said at each run, kept beside what the site was given.

Each did well on days that had been looked at before, so only days to come can show if it is any good. Nothing here is
published. `update` runs once the forecast is out, and whatever goes wrong in it is logged and no more. `score` compares
each with the live forecast, at the run that the site's record goes by. Those of the price it scores by themselves at the first
run after the auction too: what the site was given then is kept as `live`, by run.py. AGILE_SHADOW=0 leaves it all out.

- `range_14`: a low and a high for each half hour. A tenth of the past prices were further out on each side, as a share of the
  usual price of the last 14 days, for forecasts that were as far from it as this one. It took the place of `range`, which
  went by 28 days and by groups with steps between them. What that said is still in the archive, and is not scored.
- `surface`: the price of each half hour 2 and 3 days ahead. When Britain needs little beyond its wind and nuclear power,
  it is the live one, moved by how far out it was at such times before, given Germany's residual load.
- `map`: the price of each half hour 2 and 3 days ahead. Where it is low, it is what such a low forecast, as a share of the
  usual price, came to before.
- `cheap`: the price of each half hour 2 days ahead and more. Where the models that learn from years say that it is low, it is
  what they say, and not their mean with those of the last weeks. The last miss is carried forward after that, as in the
  live forecast.
- `cheap_map`: what `map` would make of `cheap`, learnt from what that said before.
- `with_chronos_small` or `with_chronos_tiny`, and either with `_map` after it: the forecast with one more model in it, and the map on top.
  See chronos.py, which adds them once this is done. They took the place of `chronos_small` and `chronos_tiny`, which had no say in
  the next day. What those said is still in the archive, and is neither scored nor learnt from.
- `without_chronos`: once the site is given `with_chronos_small` itself, the forecast of before, for the same half hours. That run keeps
  neither `with_chronos_small` nor its map: they are the live forecast and `map`. run.py adds it.
- `edf`: the chance of a free day on EDF's FreePhase from the spread of past prices in the forest that learns from years,
  and the mean of that chance and the site's.

All but the last learn from the live forecasts of past mornings, and from those that `shadow-past` added. They only learn from
those made in the way of the present one, as `model.way` says it: a forecast that makes less of a mistake must not be put right
for that mistake. So after a change they wait until there are enough again, and `score` starts again too. Only with Chronos put in
or taken out they needn't wait: of a morning made in the one way the archive has what the forecast would have been in the other.
`cheap` and `edf` go by the forecast without Chronos in either case.
"""

import json
import logging
import os
import signal
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from . import agilepredict, chronos_model, free_hours, model, record
from .prices import agile_from_day_ahead, day_ahead_from_agile

log = logging.getLogger(__name__)
ON = os.environ.get("AGILE_SHADOW", "1") != "0"
# The whole run has 15 minutes on the server.
LIMIT_S = 180
REGION = "A"
# How many past mornings to learn from at most, and the fewest for each method: as many as in the tests, or it says nothing.
MORNINGS = 365
RANGE_LEAST, SURFACE_LEAST, MAP_LEAST = 40, 60, 60
# To give the site what `map` says, set this to True. It then learns from what the forecast was without it, which is kept as `base`.
MAP_SHOWN = False
# Beside the files of `remake-record`: how each forecast in them was made.
WAYS = "ways.json"
# And a folder of more such files, with what `cheap` would have said.
CHEAP_FILES = "cheap"
# The method of each size of Chronos-3, whose folder of such files has the same name.
CHRONOS = {size: f"with_chronos_{size}" for size in chronos_model.SIZES.values()}
# What `model.way` says has this after it if the site was given the forecast with Chronos in it. Whoever changes what Chronos has a
# say in has to change this and the names above, or a version before that takes the one for the other after a way back.
WITH_CHRONOS = ", Chronos-3 small from the next day on"

# Of `range_14`: how many times the usual price the forecast is, and how many half hours a group needs. A smaller one is left out.
RATIOS = [-np.inf, 0.15, 0.35, 0.6, 0.8, 0.95, 1.05, 1.25, 1.6, 2.2, np.inf]
FEW = 100
# The last group, the dearest, has few. This many do there, if they are of so many days.
FEW_DEAREST, DAYS_DEAREST = 20, 3
RECENT = pd.Timedelta("14D")

# `surface` and `map` are for these days ahead.
CHEAP_AHEAD = (2, 3)
# `map` and `cheap` are for prices under CHEAP times the usual one, the median of the last 28 days.
CHEAP, USUAL = 0.7, pd.Timedelta("28D")
# Of `surface`, in MW: it is for residual demand below GATE. Then how fast the weight of a past half hour falls as Britain's
# residual demand and Germany's residual load differ. SHRINK is the weight of no correction at all.
GATE, BRITISH, GERMAN, SHRINK = 6000, 1500, 4000, 50

# Of `edf`: the prices, as multiples of the price of gas, at which the forest's spread is worked out.
GRID = np.r_[-15:20:0.125, 20:160:1.0]
# At or below this mean price of the auction, in GBP/MWh, a whole band is free.
LINE = -10 * free_hours.SHIFT / free_hours.MULTIPLIER
FEWEST_HOURS = 20
SURE = 0.005


class TooLong(BaseException):
    """Not an Exception, so that what stops one method alone does not catch it."""


@contextmanager
def time_limit(seconds):
    def stop(*_):
        raise TooLong

    before = signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)


# ------------------------------------------------------------ what there is to learn from


def usual_price(prices, moment, last=USUAL):
    """The median of the last 28 days, or of `last`, up to the last price that was out at `moment`."""
    out = model.price_out(prices.index) + pd.Timedelta("1h") <= moment
    return prices[out & (prices.index >= moment - last)].median()


def past_forecasts(archive, now, prices, way):
    """What was forecast on each morning before `now`, in the same `way`, for the half hours 1 to 6 days ahead whose price has come out since.

    Of a morning made in the other way, with Chronos or without, it is what a method said the forecast would have been in this one.
    """
    other, method = (way.removesuffix(WITH_CHRONOS), CHRONOS["small"]) if way.endswith(WITH_CHRONOS) else (way + WITH_CHRONOS, "without_chronos")
    ways = archive.ways()
    said = {made for made in archive.shadow_runs(method) if ways.get(made) == other}
    alike = {made for made, how in ways.items() if how == way} | said
    added = {made: rows["value"] for made, rows in archive.shadow("past").groupby("made") if made in alike}
    shown = record.counted([made for made in archive.shown_runs(pd.Timestamp(0, tz="UTC"), now) if made < now and made in alike])
    runs = record.counted([made for made in added if made < now]) | shown
    bases = {made: rows["value"] for made, rows in archive.shadow("base").groupby("made")}
    tables = []
    for day in sorted(runs)[-MORNINGS:]:
        made = runs[day]
        price = archive.shown(made)["day_ahead"] if shown.get(day) == made else added[made]
        price = bases[made].combine_first(price) if made in bases else price
        price = archive.shadow(method, made)["value"].combine_first(price) if made in said else price
        table = pd.DataFrame({"made": made, "price": price, "real": prices.reindex(price.index), "ahead": model.days_ahead(price.index, made), "usual": usual_price(prices, made)})
        tables.append(table[table["ahead"].isin(record.AHEAD)].dropna().assign(recent=usual_price(prices, made, RECENT)))
    return pd.concat(tables) if tables else pd.DataFrame(columns=["made", "price", "real", "ahead", "usual", "recent"])


# ------------------------------------------------------------ the methods


def price_range(past, ahead):
    """The low and the high of each half hour of `ahead`, which has its `price`, how many days `ahead` it is and the `recent` usual price. So does `past`, with the `real` price.

    Each group of past forecasts gives how far out its middle one could be. Between those, the range goes along a straight line.
    """
    group = lambda table: np.select([table["ahead"] == 1, table["ahead"] <= 3], [1, 2], 4)
    sides = pd.DataFrame(np.nan, index=ahead.index, columns=["value", "other"])
    for which in np.unique(group(ahead)):
        known, here = past[group(past) == which], group(ahead) == which
        misses = pd.DataFrame({"ratio": known["price"] / known["recent"], "miss": (known["real"] - known["price"]) / known["recent"]})
        points = []
        for number, some in misses.groupby(pd.cut(misses["ratio"], RATIOS, labels=False).to_numpy()):
            dearest = number == len(RATIOS) - 2
            if len(some) >= FEW or dearest and len(some) >= FEW_DEAREST and _days(some.index) >= DAYS_DEAREST:
                points.append((some["ratio"].median(), *some["miss"].quantile([0.1, 0.9])))
        if points:
            middle, *shares = zip(*points)
            price, recent = ahead.loc[here, "price"], ahead.loc[here, "recent"]
            for side, share in zip(sides, shares):
                sides.loc[here, side] = price + np.interp(price / recent, middle, share) * recent
    return sides.dropna()


def surface(past, ahead):
    """The price of each half hour of `ahead`, which has its `price`, `resid_demand` and `de_resid`. So does `past`.

    The live forecast says which half hours of a day are cheaper, and this how cheap. It makes none free that was not.
    """
    price, low = ahead["price"].to_numpy(dtype=float), (ahead["resid_demand"] < GATE).to_numpy() & ahead["de_resid"].notna().to_numpy()
    past = past[(past["resid_demand"] < GATE) & past["de_resid"].notna()]
    if not low.any() or not len(past):
        return ahead["price"].rename("value").to_frame()
    apart = lambda name, width: ((ahead.loc[low, name].to_numpy(dtype=float)[:, None] - past[name].to_numpy(dtype=float)) / width) ** 2
    weight = np.exp(-apart("resid_demand", BRITISH) - apart("de_resid", GERMAN))
    moved = price.copy()
    moved[low] += weight @ (past["real"] - past["price"]).to_numpy(dtype=float) / (weight.sum(axis=1) + SHRINK)
    for rows in pd.Series(np.arange(len(ahead))).groupby(ahead.index.tz_convert(record.LONDON).date).indices.values():
        moved[rows[np.argsort(price[rows], kind="stable")]] = np.sort(moved[rows])
    return pd.DataFrame({"value": _none_free(ahead["price"], moved)}, index=ahead.index)


def _none_free(price, moved):
    """`moved`, but just above free where it would make a half hour free that was not by `price`, in the order of `price`."""
    free, price = day_ahead_from_agile(pd.Series(0.0, index=price.index), REGION).to_numpy(), price.to_numpy(dtype=float)
    return np.where((price > free) & (moved <= free), free + 0.01 + 1e-4 * (price - price.min()), moved)


def cheap_map(past, ahead):
    """The price of each half hour of `ahead`, which has its `price` and the `usual` one. So does `past`, with the `real` one.

    A forecast under CHEAP times the usual price becomes what such forecasts came to: the rising curve that is
    nearest to the past ones. It makes none free that was not.
    """
    said, low = ahead["price"].copy(), ahead["price"] < CHEAP * ahead["usual"]
    if low.any() and len(past):
        curve = IsotonicRegression(out_of_bounds="clip").fit(past["price"] / past["usual"], past["real"] / past["usual"])
        cheap = ahead[low]
        # The curve has steps. A little of the forecast keeps the order of the half hours on one.
        said[low] = _none_free(cheap["price"], curve.predict(cheap["price"] / cheap["usual"]) * cheap["usual"].to_numpy() + 0.001 * cheap["price"].to_numpy())
    return said.rename("value").to_frame()


def cheap(raw, fc, usual, now):
    """The forecast `fc`, but where the second set of models, `by_years` in `raw`, says less than CHEAP times the usual price 2 days ahead or more, with that alone in place of the mean of both."""
    low = (raw["by_years"] < CHEAP * usual) & (model.days_ahead(raw.index, now) >= 2)
    # `fc` has the last miss carried forward, so what it moved by is kept.
    return fc["day_ahead"] + (raw["by_years"] - raw["day_ahead"]).where(low, 0.0)


def forest_spread(forest, X, y, rows, *marks):
    """For each of `marks`, a figure of every example, the share of a forest's say in each of `rows` that is of examples with a mark up to each of GRID."""
    weights = np.asarray(agilepredict.sample_weights(y), dtype=float)
    fill = lambda table: table.fillna(forest.fill_values).to_numpy(dtype=np.float32)
    X, asked_of, trees = fill(X), fill(rows), forest.model.estimators_
    columns = len(GRID) + 1
    steps = [np.searchsorted(GRID, mark, side="left") for mark in marks]
    totals = [np.zeros((len(rows), columns)) for _ in marks]
    # One tree at a time, as the leaves of all of them would take 200 MB.
    for tree in trees:
        leaf, asked = tree.tree_.apply(X), tree.tree_.apply(asked_of)
        count = max(leaf.max(), asked.max()) + 1
        whole = np.bincount(leaf, weights, count)[asked][:, None]
        for step, total in zip(steps, totals):
            total += np.bincount(leaf * columns + step, weights, count * columns).reshape(count, columns)[asked] / whole
    return [total.cumsum(axis=1)[:, :-1] / len(trees) for total in totals]


def free_days(trained, examples, raw, price, now):
    """The forest's chance that each of the next six days of EDF's has a free hour.

    `raw` has the inputs of each half hour, and `price` the final forecast. The spread is moved so that its mean is that.
    `examples` gives what the forest learnt from, for a list of inputs.
    """
    raw = raw[raw["gas_ttf"].notna() & price.reindex(raw.index).notna()]
    day, band = free_hours.edf_day(raw.index), free_hours.bands(raw.index)
    wanted = np.isin((day - free_hours.today(now)).days, free_hours.AHEAD) & (band != "red")
    raw, day, band = raw[wanted], day[wanted], band[wanted]
    parts, left = [], pd.Series(True, index=raw.index)
    for number, fitted in enumerate(trained):
        gaps = [name for name in model.GAPS if name in fitted["features"]]
        here = left & (raw[gaps].notna().all(axis=1) | (number == len(trained) - 1))
        left &= ~here
        if not fitted["long"] or not here.any():
            continue
        X, y = examples(fitted["features"])
        rows, gas, forest = raw.loc[here, fitted["features"]], raw.loc[here, "gas_ttf"].to_numpy(dtype=float), fitted["long"][-1]
        key = [free_hours.edf_day(X.index), free_hours.bands(X.index)]
        by_half_hour, by_band = forest_spread(forest, X, y, rows, y.to_numpy(), y.groupby(key).transform("mean").to_numpy())
        shift = pd.Series(price.reindex(rows.index).to_numpy() - forest.predict(rows) * gas, index=rows.index)
        parts.append(pd.DataFrame({"shift": shift, "gas": gas, "half_hour": list(by_half_hour), "band": list(by_band)}, index=rows.index))
    if not parts:
        return pd.Series(dtype=float)
    table = pd.concat(parts).reindex(raw.index).assign(day=day, of=band).dropna(subset=["shift"])
    # A band moves as a whole.
    table["whole"] = table.groupby(["day", "of"])["shift"].transform("mean")
    up_to = lambda line, shift, spread: [np.interp((line - by) / gas, GRID, shares) for by, gas, shares in zip(table[shift], table["gas"], table[spread])]
    chances = pd.DataFrame({"day": table["day"], "of": table["of"], "hour": table.index.floor("1h"), "alone": up_to(0.0, "shift", "half_hour"), "with": up_to(LINE, "whole", "band")})
    chances = chances.groupby(["day", "of", "hour"])[["alone", "with"]].mean()
    days = chances.groupby("day")
    chance = np.maximum(days["alone"].max(), chances["with"].groupby(["day", "of"]).mean().groupby("day").max())
    return chance[days.size() >= FEWEST_HOURS]


def mean_chance(one, other):
    """The mean of the log odds of two chances."""
    odds = lambda chance: np.log(np.clip(chance, SURE, 1 - SURE) / (1 - np.clip(chance, SURE, 1 - SURE)))
    return 1 / (1 + np.exp(-(odds(one) + odds(other)) / 2))


# ------------------------------------------------------------ within an update


def update(archive, now, raw, fc, trained, trained_at, holidays, cache, mixed=None, past=False):
    """Keeps what each method says at `now`. It never fails, and takes LIMIT_S seconds at most.

    `raw` is what the model said, `fc` the forecast made from it, `trained` the fits, `trained_at` their time, and `cache`
    what `train` read. `mixed` is the forecast with Chronos in it, if the site was given that. `past` leaves out prices that
    were not out at `now`, for a test on the past.
    """
    try:
        with time_limit(LIMIT_S):
            way = model.way(trained) + ("" if mixed is None else WITH_CHRONOS)
            agile, auction = model.known_prices(archive, now, past)
            ahead = _ahead(fc if mixed is None else mixed, agile, auction, now)
            if raw["by_years"].notna().any():
                ahead["cheap"] = cheap(raw, fc, usual_price(agile, now), now).reindex(ahead.index)
            before = past_forecasts(archive, now, agile, way)
            for method, say in (("range_14", _range), ("surface", _surface), ("map", _map), ("cheap", _cheap), ("cheap_map", _cheap_map)):
                keep(archive, method, now, lambda: say(archive, before, ahead, cache))
            keep(archive, "edf", now, lambda: _edf(archive, now, raw, fc["day_ahead"], trained, trained_at, holidays, cache, past))
    except TooLong:
        log.warning("the shadow methods were stopped after %d seconds", LIMIT_S)
    except Exception:
        log.exception("the shadow methods were not kept")


def _ahead(fc, agile, auction, now):
    """The half hours of a forecast that no price is out for, 1 to 6 days ahead."""
    ahead = pd.DataFrame({"price": fc["day_ahead"], "ahead": model.days_ahead(fc.index, now), "usual": usual_price(agile, now), "recent": usual_price(agile, now, RECENT), "resid_demand": fc["resid_demand"], "de_resid": fc["de_resid"]})
    return ahead[ahead["ahead"].isin(record.AHEAD) & ~ahead.index.isin(agile.index.union(auction.index))]


def with_map(archive, now, fc, way, past=False):
    """The forecast `fc`, which was made in this `way`, with what `map` says in it, and the range around that. If it can't be, `fc` as it is."""
    try:
        agile, auction = model.known_prices(archive, now, past)
        ahead = _ahead(fc, agile, auction, now)
        said = _map(archive, past_forecasts(archive, now, agile, way), ahead, None)
        # Also while it waits, so that nothing of it is ever learnt from.
        archive.add_shadow("base", now, ahead["price"].rename("value").to_frame())
        if isinstance(said, str):
            log.info("the forecast is without the map: %s", said)
            return fc
        moved = (said["value"] - ahead["price"]).reindex(fc.index).fillna(0.0)
        return fc.assign(**{name: fc[name] + moved for name in model.PRICES})
    except Exception:
        log.exception("the forecast is without the map")
        return fc


def keep(archive, method, now, say):
    """Keeps what `say` gives. If that is text, it says why the method waits."""
    try:
        said = say()
    except Exception:
        log.exception("the shadow method %s failed", method)
        return
    if isinstance(said, str):
        log.info("the shadow method %s waits: %s", method, said)
    else:
        archive.add_shadow(method, now, said)


def _waits(before, least):
    mornings = before["made"].nunique()
    return f"it has {mornings} of {least} mornings of forecasts made like this one to learn from" if mornings < least else None


def _range(archive, before, ahead, cache):
    # Each number of days ahead waits for mornings that have it. The last ones have no price yet of the days furthest ahead.
    ready = [days for days in record.AHEAD if not _waits(before[before["ahead"] == days], RANGE_LEAST)]
    return price_range(before, ahead[ahead["ahead"].isin(ready)]).round() if ready else _waits(before, RANGE_LEAST) or "no day ahead has enough mornings yet"


def _surface(archive, before, ahead, cache):
    before = before[before["ahead"].isin(CHEAP_AHEAD)]
    waits = _waits(before, SURFACE_LEAST)
    if waits:
        return waits
    tables = []
    for made, table in before.groupby("made"):
        if made not in cache:
            cache[made] = model.inputs(archive, made)
        if cache[made] is not None:
            frame = cache[made].reindex(table.index)
            tables.append(table.assign(resid_demand=frame["demand"] - frame["bm_wind"] - frame["nuclear"], de_resid=frame["de_resid"]))
    return surface(pd.concat(tables), ahead[ahead["ahead"].isin(CHEAP_AHEAD)]).round(3)


def _map(archive, before, ahead, cache):
    before = before[before["ahead"].isin(CHEAP_AHEAD)]
    return _waits(before, MAP_LEAST) or cheap_map(before, ahead[ahead["ahead"].isin(CHEAP_AHEAD)]).round(3)


def _cheap(archive, before, ahead, cache):
    if "cheap" not in ahead:
        return f"there are no models that learnt from {model.ALONE_LEAST} days or more"
    return ahead.loc[ahead["ahead"] >= 2, "cheap"].rename("value").to_frame().round(3)


def _cheap_map(archive, before, ahead, cache):
    if "cheap" not in ahead:
        return "there is no cheap"
    return mapped(archive, "cheap", before, ahead.assign(price=ahead["cheap"]))


def mapped(archive, method, before, ahead):
    """What `map` would make of the `price` of another method in `ahead`, learnt from what that said `before`."""
    # Only of those mornings: all that a method said of a year takes 0.1 GB, and the trees may still be in memory.
    said = [archive.shadow(method, made) for made in before["made"].unique()]
    if not said:
        return _map(archive, before, ahead, None)
    said = pd.concat(said).reset_index()[["made", "start", "value"]]
    before = before.rename_axis("start").reset_index().merge(said, on=["made", "start"]).set_index("start")
    return _map(archive, before.assign(price=before["value"]), ahead, None)


def _edf(archive, now, raw, price, trained, trained_at, holidays, cache, past):
    if not any(fitted["long"] for fitted in trained):
        return "there is no forest that learns from years"
    # What the forest learnt from, as it was when it did. Prices that came out since only add to it.
    daily = model.daily_forecasts(archive, trained_at, cache)
    if daily[0] is None:
        return "the archive has too few days"
    prices = model.known_prices(archive, now, past)
    chance = free_days(trained, lambda features: model.long_examples(*daily, *prices, holidays, trained_at, features), raw, price, now)
    auction = free_hours.known_auction(archive, now, past)
    chance = chance[[free_hours.free_hours(auction, day) is None for day in chance.index]]
    site = {pd.Timestamp(day): said for day, given in archive.free_days(f"{now:%Y-%m-%d}").items() for made, said, _ in given if made == now}
    both = mean_chance(chance, pd.Series(site, dtype=float).reindex(chance.index))
    return pd.DataFrame({"value": chance.to_numpy(), "other": both.to_numpy()}, index=pd.DatetimeIndex([free_hours.hours(day)[0] for day in chance.index], tz="UTC")).round(3)


def add_past(archive, folder):
    """Forecasts of the past to learn from, out of the files that `remake-record` makes. Those that nothing says the way of are left out."""
    folder, runs, left = Path(folder), set(), set()
    told = folder / WAYS
    ways = json.loads(told.read_text()) if told.exists() else {}
    live = set(archive.shown_runs(pd.Timestamp(0, tz="UTC"), pd.Timestamp.now(tz="UTC")))
    for method, path in [(method, path) for method, files in (("past", folder), ("cheap", folder / CHEAP_FILES), *((method, folder / method) for method in CHRONOS.values())) for path in sorted(files.glob("????-??.json"))]:
        by_run = {}
        for day, found in json.loads(path.read_text())["days"].items():
            for said in found["ahead"].values():
                by_run.setdefault(said["made"], []).append(pd.Series(said["price"], index=record.half_hours(pd.Timestamp(day)), dtype=float))
        for made, prices in by_run.items():
            moment = pd.Timestamp(made, unit="s", tz="UTC")
            # What the site was given at the same moment comes first anyway.
            if str(made) not in ways or moment in live:
                left.add(made)
                continue
            archive.add_shadow(method, moment, pd.concat(prices).rename("value").to_frame())
            archive.add_way(moment, ways[str(made)])
            runs.add(made)
    log.info("added the forecasts of %d runs to learn from", len(runs))
    if left:
        log.warning("left out %d runs: %s does not say how they were made, or the site was given a forecast at that moment", len(left), WAYS)


# ------------------------------------------------------------ how they did

PRICE_EDGES, PRICE_NAMES = [-np.inf, 5, 15, 25, 40, np.inf], ["5p or less", "5p to 15p", "15p to 25p", "25p to 40p", "over 40p"]
AHEAD_GROUPS = (("1 day ahead", (1,)), ("2 to 3 days ahead", (2, 3)), ("4 to 6 days ahead", (4, 5, 6)))


def _days(starts):
    return starts.tz_convert(record.LONDON).normalize().nunique()


def _alike(archive):
    """The runs whose forecast was made like the last one's, and how that was. A method beside others would be up against something else.

    A run that had to do without Chronos does not start the score again: with Chronos in one of the last four, that is the way that counts.
    """
    shown, ways = archive.shown_runs(pd.Timestamp(0, tz="UTC"), pd.Timestamp.max.tz_localize("UTC").floor("s")), archive.ways()
    last = [ways.get(made) for made in shown[-4:]]
    way = next((way for way in last if way and way.endswith(WITH_CHRONOS)), last[-1] if last else None)
    return [made for made in shown if ways.get(made) == way], way


def _live(archive, after):
    """By its time, what the site was given at the run of each day that counts: the one that its record goes by, or the first `after` the auction."""
    alike, way = _alike(archive)
    if not after:
        return {made: archive.shown(made) for made in record.counted(alike).values()}
    # Only the runs that knew tomorrow's prices have these.
    runs = {made: rows["value"].rename("day_ahead").to_frame() for made, rows in archive.shadow("live").groupby("made")}
    first = {made.tz_convert(record.LONDON).date(): made for made in sorted(runs, reverse=True)}
    ways = archive.ways()
    return {made: runs[made] for made in first.values() if ways.get(made) == way}


def _beside(archive, method, after=False):
    """What a method said at the runs of `_live`, beside the live forecast and the real price. In pence with VAT."""
    live, said, real = _live(archive, after), archive.shadow(method), model.day_ahead(archive)
    tables = []
    for made, rows in said[said["made"].isin(live)].groupby("made"):
        table = rows[["value", "other"]].join(live[made], how="inner").assign(real=real.reindex(rows.index))
        table = table.apply(lambda column: agile_from_day_ahead(column.astype(float), REGION))
        tables.append(table.assign(made=made, ahead=model.days_ahead(table.index, made)))
    return pd.concat(tables).dropna(subset=["real", "value"]) if tables else None


def _score_range(archive):
    table = _beside(archive, "range_14")
    if table is None or not len(table):
        return ["nothing to compare yet"]
    lines = []
    for title, ahead in AHEAD_GROUPS:
        part = table[table["ahead"].isin(ahead)]
        if not len(part):
            continue
        groups = [("all", part), *part.groupby(pd.cut(part["day_ahead"], PRICE_EDGES, labels=PRICE_NAMES), observed=True)]
        rows = []
        for name, some in groups:
            row, by_day = {"forecast": name, "days": _days(some.index), "half hours": len(some)}, {}
            for who, low, high in (("live", some["day_ahead_low"], some["day_ahead_high"]), ("range_14", some["value"], some["other"])):
                points = high - low + 10 * ((low - some["real"]).clip(lower=0) + (some["real"] - high).clip(lower=0))
                by_day[who] = points.groupby(some.index.tz_convert(record.LONDON).date).mean()
                row |= {f"{who} holds": f"{some['real'].between(low, high).mean():.0%}", f"{who} width": round((high - low).mean(), 1), f"{who} score": round(points.mean(), 2), f"{who} by day": round(by_day[who].mean(), 2)}
            rows.append(row | {"better days": (by_day["range_14"] < by_day["live"]).sum()})
        lines += [title, pd.DataFrame(rows).to_string(index=False)]
    return lines + ["A range should hold 80%. Its score is its width and ten times how far outside it the price was, so lower is better. `by day` counts each day alike, and `better days` are those on which range_14 scored lower than the live range."]


def _score_price(archive, method, after, group=1):
    title, days = AHEAD_GROUPS[group]
    table = _beside(archive, method, after)
    table = None if table is None else table[table["ahead"].isin(days)]
    if table is None or not len(table):
        return ["nothing to compare yet"]
    rows = []
    for name, some in (("all", table), ("5p or less", table[table["real"] <= 5]), ("over 5p", table[table["real"] > 5])):
        rows.append({"real price": name, "days": _days(some.index), "half hours": len(some)} | {f"{who} error": round((some[column] - some["real"]).abs().mean(), 2) for who, column in (("live", "day_ahead"), (method, "value"))})

    def free(column):
        said = table[column] <= 0
        return f"{said.sum()} half hours, {(said & (table['real'] <= 0)).sum()} rightly" + (f" ({(table.loc[said, 'real'] <= 0).mean():.0%})" if said.any() else "")

    return [title, pd.DataFrame(rows).to_string(index=False), f"Said to be free: live {free('day_ahead')}, {method} {free('value')}"]


def _score_edf(archive):
    site = {(made, day): chance for day, given in archive.free_days("2000-01-01").items() for made, chance, replayed in given if not replayed}
    auction, runs, rows = archive.auction(), set(record.counted(archive.free_runs()).values()), []
    for made, said in archive.shadow("edf").groupby("made"):
        for start, value, other in zip(said.index, said["value"], said["other"]):
            day = free_hours.edf_day(pd.DatetimeIndex([start]))[0]
            free, given = free_hours.free_hours(auction, day), site.get((made, f"{day:%Y-%m-%d}"))
            if made in runs and free is not None and given is not None and pd.notna(other):
                rows.append({"day": day, "ahead": (day - free_hours.today(made)).days, "free": bool(free.any()), "site": given, "forest": value, "mean of both": other})
    if not rows:
        return ["nothing to compare yet"]
    table, found = pd.DataFrame(rows), []
    for title, ahead in AHEAD_GROUPS:
        part = table[table["ahead"].isin(ahead)]
        if len(part):
            brier = {name: round(((part[name] - part["free"]) ** 2).mean(), 4) for name in ("site", "forest", "mean of both")}
            found.append({"": title, "days": part["day"].nunique(), "free days": part.loc[part["free"], "day"].nunique()} | brier)
    return [pd.DataFrame(found).to_string(index=False), "The Brier score is the mean square of how far out a chance was, so lower is better."]


BEFORE = "BEFORE THE AUCTION: each day's last run before the hourly auction, mostly that of 11:15. The site's record goes by it."
AFTER = "AFTER THE AUCTION: each day's first run that knew the next day's prices, mostly that of 11:40 UTC. The site shows such a forecast from about noon on."


def _score_prices(archive, after):
    """A title and what to write under it for each method of the price. Those with Chronos in them are there once they have said something.

    If the site is given Chronos, the forecast without it takes their place. Of the next day there is only something to say before the auction.
    """
    when = "after the auction" if after else "before the auction"
    shown = (_alike(archive)[1] or "").endswith(WITH_CHRONOS)
    chronos = [] if shown else [method for method in CHRONOS.values() if not archive.shadow(method).empty]
    for method in ("surface", "map", "cheap", "cheap_map", *(["without_chronos"] if shown else []), *(name for method in chronos for name in (method, f"{method}_map"))):
        yield f"{method.upper().replace('_', ' ')}, {when}", _score_price(archive, method, after)
    for method in () if after else ["without_chronos"] if shown else chronos:
        yield f"{method.upper().replace('_', ' ')} the next day, {when}", _score_price(archive, method, after, 0)
    if shown:
        yield f"WITHOUT CHRONOS further ahead, {when}", _score_price(archive, "without_chronos", after, 2)
    for method in chronos:
        yield f"{method.upper().replace('_', ' ')} further ahead, {when}. Only watched: on past days tiny did worse there at low prices", _score_price(archive, method, after, 2)


def score(archive):
    """How each did on the days since it began, beside the live forecast. In pence with VAT, in region A."""
    alike, way = _alike(archive)
    head = [f"The live forecast is made with: {way}. All but EDF is of runs like that alone, since {alike[0]:%Y-%m-%d}."] if way else []
    if way and way.endswith(WITH_CHRONOS):
        since = archive.shown_runs(alike[0], pd.Timestamp.max.tz_localize("UTC").floor("s"))
        head.append(f"Of the {len(since)} runs before the auction since then, {len(since) - len(alike)} had to do without Chronos.")
    before = [("RANGE, before the auction", _score_range(archive)), *_score_prices(archive, False), ("EDF, the chance of a free day, before the auction", _score_edf(archive))]
    parts = lambda titled: ["\n".join([title, *lines]) for title, lines in titled]
    return "\n\n".join([*head, BEFORE, *parts(before), AFTER, *parts(_score_prices(archive, True))])
