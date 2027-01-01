"""`remake-record`: the record of a time before this ran, for the site to begin with.

These are not forecasts that anybody was shown. Each is what the model of now
would have said then, from only what was public, so whoever shows them has to
say so. They lack NESO's 14-day wind forecast, of which nobody keeps old
copies: it is there for most of the next two days, and for none after them.

`ways.json` beside the files says how each was made, and the folders `cheap` and `with_chronos_small` or `with_chronos_tiny` have
what those methods of shadow.py would have said, the second only if the weights of chronos.py are there. All are for `shadow-past`, and not for the site.
"""

import json
import logging
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path

import pandas as pd

from . import chronos, model, output, record, shadow
from .archive import Archive
from .prices import LONDON
from .score import Remade

log = logging.getLogger(__name__)
# The inputs of each forecast, kept in each process from one job to the next.
_inputs = {}


def _forecast(job):
    path, day, bank_holidays = job
    made = pd.Timestamp(f"{day:%Y-%m-%d} 11:15", tz=LONDON).tz_convert("UTC")
    with closing(Archive(path)) as archive:
        remade = Remade(archive, bank_holidays, _inputs)
        shown = remade.shown(made)
        if shown is None:
            log.info("%s: no inputs", f"{day:%Y-%m-%d}")
            return day, None
        raw, usual = remade.model(made), shadow.usual_price(model.known_prices(archive, made, past=True)[0], made)
        said = {} if raw["by_years"].isna().all() else {shadow.CHEAP_FILES: shadow.cheap(raw, shown, usual, made)}
        mixed = chronos.remade(archive, remade, made, usual)
        if mixed is not None:
            method, price = mixed
            said[method] = price
    log.info("%s: %s", f"{day:%Y-%m-%d}", f"{len(shown)} half hours, made with: {remade.ways[made]}{', and ' + ' and '.join(said) if said else ''}")
    return day, (made, shown[model.PRICES], remade.ways[made], said)


def add_after_auction(folder, auction, remade=()):
    """Fills in the forecasts of after the hourly auction in the files that lack them, and makes those of the days of `remade` again.

    That is the one of 11:15 with the auction's prices in place of its own, as `model.finish` does it. No model learns
    again, so the hour from 23:00, which is in the next day's auction, stays as it was said at 11:15.
    """
    for path in sorted(Path(folder).glob("????-??.json")):
        content, added = json.loads(path.read_text()), 0
        for day, found in content["days"].items():
            index = record.half_hours(pd.Timestamp(day))
            sold = auction.reindex(index)
            # Both have the last hour, but not at the time.
            sold = sold[model.price_out(index) == model.price_out(index[:1])[0]]
            if ("auction" in found and day not in remade) or "1" not in found["ahead"] or sold.isna().any():
                continue
            made = record.counts_until(pd.Timestamp(day) - pd.Timedelta("1D")) + pd.Timedelta("10min")
            said = pd.DataFrame({name: found["ahead"]["1"][of] for name, of in zip(model.PRICES, ("price", "low", "high"))}, index=index, dtype=float)
            below, above = model.AUCTION_BAND
            said.loc[sold.index] = pd.DataFrame({"day_ahead": sold, "day_ahead_low": sold - below, "day_ahead_high": sold + above})
            found["auction"], added = record.said_of(made, said, index), added + 1
        if added:
            output.write_json(path, content)
        log.info("%s: %d forecasts after the auction added", path.name, added)


def remake(path, folder, since, until, jobs, bank_holidays):
    days = pd.date_range(since - pd.Timedelta(days=record.AHEAD[-1]), until - pd.Timedelta("1D"), freq="D")
    with ProcessPoolExecutor(jobs) as pool:
        found = {day: found for day, found in pool.map(_forecast, [(path, day, bank_holidays) for day in days]) if found}
    forecasts = {day: (made, prices) for day, (made, prices, _, _) in found.items()}
    with closing(Archive(path)) as archive:
        real = model.day_ahead(archive)
        # The week before has its prices alone, which the site's simple guess of the first days needs.
        record.write(folder, real, {}, since - pd.Timedelta("7D"), since - pd.Timedelta("1D"))
        record.write(folder, real, forecasts, since, until)
        add_after_auction(folder, archive.auction(), {f"{day:%Y-%m-%d}" for day in pd.date_range(since, until, freq="D")})
        for name in (shadow.CHEAP_FILES, *shadow.CHRONOS.values()):
            # The range goes with the price, as in the live forecast.
            others = {day: (made, model.with_price(prices, said[name]).loc[said[name].index]) for day, (made, prices, _, said) in found.items() if name in said}
            if others:
                record.write(Path(folder) / name, real, others, since, until)
    path = Path(folder) / shadow.WAYS
    ways = json.loads(path.read_text()) if path.exists() else {}
    output.write_json(path, ways | {str(int(made.timestamp())): way for made, _, way, _ in found.values()})
