"""EDF's FreePhase Dynamic, for the alerts: the prices EDF has published, and a forecast of them made from Agile's.

EDF prices three bands of the day, from the hourly auction for its day, which runs from 23:00 to 23:00:

    price without VAT = multiplier x the band's average wholesale price + peak charge (red) - 3.34p, from 0p to 75p with VAT

A model that learnt from that auction did no better than the forecast of Agile put through this formula: see README.md.
From late morning until Octopus publishes tomorrow's prices, that forecast has the auction's own results for tomorrow,
so what comes of it is then nearly what EDF will publish. The site does the same in src/app/home/freephaseForecast.ts.

Like published.py, this imports none of the libraries of the forecast.
"""

import json
from datetime import datetime, timedelta
from pathlib import Path

from . import published
from .published import LONDON, on_day, seconds

NAME = "edf.json"
# Multiplier and peak charge, for prices in pence. As on EDF's page on 28 December 2026, which says that they change every April:
# check them, and SHIFT, on 1 April 2027.
FACTORS = {
    "A": (2.05, 13.16),
    "B": (2.05, 6.46),
    "C": (2.15, 9.29),
    "D": (2.17, 7.52),
    "E": (2.03, 7.04),
    "F": (2.03, 6.08),
    "G": (2.08, 11.06),
    "H": (2.08, 8.6),
    "J": (2.01, 15.54),
    "K": (2.08, 8.64),
    "L": (2.01, 11.26),
    "M": (2.04, 4.35),
    "N": (2.05, 7.21),
    "P": (2.2, 6.48),
}
# Agile's, for prices in pence. As in prices.py, which needs those libraries.
AGILE = {
    "A": (2.1, 13),
    "B": (2.0, 14),
    "C": (2.0, 12),
    "D": (2.2, 13),
    "E": (2.1, 12),
    "F": (2.1, 12),
    "G": (2.1, 12),
    "H": (2.1, 12),
    "J": (2.2, 12),
    "K": (2.2, 12),
    "L": (2.3, 11),
    "M": (2.0, 13),
    "N": (2.1, 13),
    "P": (2.4, 12),
}
# What both have taken off since April 2026, before VAT.
SHIFT = -3.34
CAP = 75
# What costs less, in pence, counts as free: the auction's prices are rounded.
NOTHING = 0.05
VAT_ENDED, VAT_RETURNS = on_day(datetime(2026, 10, 1)), on_day(datetime(2027, 7, 1))
# Half hours in each band. The clocks change in green's, which can have two fewer.
FEWEST = {"green": 12, "amber": 28, "red": 6}


def band_of(start):
    hour = datetime.fromtimestamp(start, LONDON).hour
    return "green" if hour >= 23 or hour < 6 else "red" if 16 <= hour < 19 else "amber"


def edf_day(start):
    """The date of EDF's day, which begins at 23:00 the evening before."""
    local = datetime.fromtimestamp(start, LONDON)
    return local.date() + timedelta(days=local.hour == 23)


def _vat(start):
    return 1.0 if VAT_ENDED <= start < VAT_RETURNS else 1.05


def _wholesale(price, start, region):
    multiplier, peak = AGILE[region]
    return (price / _vat(start) - SHIFT - (peak if band_of(start) == "red" else 0)) / multiplier


def from_agile(prices, region):
    """(start, price, low, high) of each half hour, with VAT, from those of Agile's forecast. A band that it has only some of is left out.

    It does not say which single hours are free: free_hours.py does.
    """
    multiplier, peak = FACTORS[region]
    bands = {}
    for start, *agile in sorted(prices):
        bands.setdefault((edf_day(start), band_of(start)), []).append((start, [_wholesale(price, start, region) for price in agile]))
    found = []
    for (_, band), slots in bands.items():
        if len(slots) < FEWEST[band]:
            continue
        means = [sum(column) / len(slots) for column in zip(*(wholesale for _, wholesale in slots))]
        before_vat = [multiplier * mean + (peak if band == "red" else 0) + SHIFT for mean in means]
        # VAT changes at midnight, in the middle of green.
        found += [(start, *(min(CAP, max(0.0, price * _vat(start))) for price in before_vat)) for start, _ in slots]
    return sorted(found)


def forecast(public, region):
    """When the forecast was made, and its half hours as `from_agile` gives them. Raises OSError, ValueError, KeyError or TypeError without one."""
    [made] = json.loads((Path(public) / "forecast" / f"{region}.json").read_text())
    rows = [(seconds(price["date_time"]), price["agile_pred"], price["agile_low"], price["agile_high"]) for price in made["prices"]]
    return seconds(made["created_at"]), from_agile(rows, region)


def read(folder):
    """What edf.py wrote to the folder of prices, or None: {product, listed, regions: {A: {checked, start, halfHours}}}."""
    file = published.read(Path(folder) / NAME, "made", "product", "listed", "regions")
    try:
        for series in file["regions"].values() if file else ():
            series["checked"] + published.ends(series)
        return file
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        return None


def half_hours(public, region):
    """(start, price with VAT) of each that EDF has published, from the start of yesterday on. None without any."""
    file = read(Path(public) / "prices")
    series = file and file["regions"].get(region)
    return published.half_hours(series) if series else None
