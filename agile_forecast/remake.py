"""`remake-record`: the record of a time before this ran, for the site to begin with.

These are not forecasts that anybody was shown. Each is what the model of now
would have said then, from only what was public, so whoever shows them has to
say so. They lack NESO's 14-day wind forecast, of which nobody keeps old
copies: it is there for most of the next two days, and for none after them.
"""

import logging
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing

import pandas as pd

from . import model, record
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
        shown = Remade(archive, bank_holidays, _inputs).shown(made)
    log.info("%s: %s", f"{day:%Y-%m-%d}", "no inputs" if shown is None else f"{len(shown)} half hours")
    return day, None if shown is None else (made, shown[model.PRICES])


def remake(path, folder, since, until, jobs, bank_holidays):
    days = pd.date_range(since - pd.Timedelta(days=record.AHEAD[-1]), until - pd.Timedelta("1D"), freq="D")
    with ProcessPoolExecutor(jobs) as pool:
        forecasts = {day: found for day, found in pool.map(_forecast, [(path, day, bank_holidays) for day in days]) if found}
    with closing(Archive(path)) as archive:
        real = model.day_ahead(archive)
        # The week before has its prices alone, which the site's simple guess of the first days needs.
        record.write(folder, real, {}, since - pd.Timedelta("7D"), since - pd.Timedelta("1D"))
        record.write(folder, real, forecasts, since, until)
