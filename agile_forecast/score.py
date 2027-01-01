"""How the model would have done in the past: trained again before each forecast, on only what was public then."""

import pandas as pd

from . import metrics, model
from .prices import agile_from_day_ahead

REGION = "A"


class Remade:
    """Forecasts of the past, made again. `cache`, a dictionary, keeps the inputs of each from one to the next."""

    def __init__(self, archive, bank_holidays, cache=None):
        self.archive, self.bank_holidays, self.cache = archive, bank_holidays, {} if cache is None else cache
        self.raw, self.ways = {}, {}

    def model(self, moment):
        """What the model said, before the last miss was carried forward and known prices put in. None without the inputs."""
        if moment not in self.raw:
            frame, self.raw[moment] = model.inputs(self.archive, moment), None
            if frame is not None:
                trained = model.train(self.archive, moment, frame, self.bank_holidays, past=True, cache=self.cache)
                self.raw[moment], self.ways[moment] = model.predict(trained, frame, self.bank_holidays, moment), model.way(trained)
        return self.raw[moment]

    def _earlier(self, first, last):
        for run in reversed(self.archive.run_times(first, last)):
            if self.model(run) is not None:
                return self.model(run)["day_ahead"]
        return pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))

    def shown(self, moment):
        """What the site would have shown. None without the inputs."""
        fc = self.model(moment)
        return None if fc is None else model.finish(fc, *model.known_prices(self.archive, moment, past=True), self._earlier, moment)


def replay(archive, moments, bank_holidays):
    """For one region in pence with VAT, a row for each half hour of each forecast whose price Octopus had not given out.

    `ours` is what the site would have shown, and `model` what the model said
    before the last miss was carried forward and the hourly auction put in.
    """
    actual = model.day_ahead(archive)
    remade, tables = Remade(archive, bank_holidays), []
    for moment in moments:
        fc = remade.shown(moment)
        if fc is None:
            continue
        auction = model.known_prices(archive, moment, past=True)[1]
        fc = fc[model.price_out(fc.index) > moment]
        pence = lambda series: agile_from_day_ahead(series.reindex(fc.index), REGION).to_numpy()
        tables.append(
            pd.DataFrame(
                {
                    "run": moment,
                    "start": fc.index,
                    "hours_ahead": fc["dt"].to_numpy() * 24,
                    "actual": pence(actual),
                    "ours": pence(fc["day_ahead"]),
                    "ours_low": pence(fc["day_ahead_low"]),
                    "ours_high": pence(fc["day_ahead_high"]),
                    "model": pence(remade.model(moment)["day_ahead"]),
                    "last week": pence(actual.shift(freq="7D")),
                    "settled": auction.reindex(fc.index).notna().to_numpy(),
                }
            )
        )
    return pd.concat(tables, ignore_index=True).dropna(subset=["actual", "last week"])


def report(table, names=("ours", "last week")):
    """Where nothing had settled the price, so the model's figure is used, and where the hourly auction had, so its is."""
    own, settled = table[~table["settled"]], table[table["settled"]]
    lines = ["Where nothing had settled the price:", metrics.summary(own, list(names))]
    if len(settled):
        lines += ["", "Where the hourly auction had (`model` is what the model said):", metrics.summary(settled, [*names, "model"])]
    return "\n".join(lines)
