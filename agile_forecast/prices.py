"""How an Agile price follows from the day-ahead price of electricity, and back.

The formula, the regions' factors and the shift are those of AgilePredict
(config/settings.py and config/utils.py), which checked them against Octopus's
own rates.

    price without VAT = multiplier x day-ahead + peak adder (16:00-19:00) + shift
"""

import numpy as np
import pandas as pd

LONDON = "Europe/London"

# Multiplier and peak adder. Day-ahead in GBP/MWh, prices in p/kWh without VAT.
IMPORT_FACTORS = {
    "A": (0.21, 13),
    "B": (0.20, 14),
    "C": (0.20, 12),
    "D": (0.22, 13),
    "E": (0.21, 12),
    "F": (0.21, 12),
    "G": (0.21, 12),
    "H": (0.21, 12),
    "J": (0.22, 12),
    "K": (0.22, 12),
    "L": (0.23, 11),
    "M": (0.20, 13),
    "N": (0.21, 13),
    "P": (0.24, 12),
}
REGIONS = tuple(IMPORT_FACTORS)

# Each applies from midnight in London on its date.
SHIFTS = (("2000-01-01", 0.0), ("2026-04-01", -3.34))
VAT = (("2000-01-01", 0.05), ("2026-10-01", 0.0), ("2027-07-01", 0.05))

# The most Agile charges, without VAT.
CAP = 95.23

# Any region would do to work the day-ahead price out from.
REFERENCE_REGION = "G"
# Of its export tariff: multiplier, base and peak adder.
EXPORT_FACTORS = (0.096, 1.10, 5.89)


def _stepped(steps, index):
    starts = pd.DatetimeIndex([pd.Timestamp(day, tz=LONDON) for day, _ in steps]).tz_convert("UTC").as_unit("ns")
    values = np.array([value for _, value in steps])
    return values[starts.searchsorted(index.tz_convert("UTC").as_unit("ns"), side="right") - 1]


def is_peak(index):
    hours = index.tz_convert(LONDON).hour
    return np.asarray((hours >= 16) & (hours < 19))


def capped(without_vat):
    return without_vat.to_numpy(dtype=float) >= CAP - 0.005


def day_ahead_from_export(price):
    """From the export tariff, which has no cap and no VAT."""
    multiplier, base, adder = EXPORT_FACTORS
    return (price - adder * is_peak(price.index) - base) / multiplier


def day_ahead_from_agile(without_vat, region=REFERENCE_REGION):
    """The day-ahead price behind each Agile price. Missing where the cap hides it."""
    multiplier, adder = IMPORT_FACTORS[region]
    index = without_vat.index
    price = without_vat.to_numpy(dtype=float)
    day_ahead = (price - _stepped(SHIFTS, index) - adder * is_peak(index)) / multiplier
    return pd.Series(np.where(capped(without_vat), np.nan, day_ahead), index=index, name="day_ahead")


def agile_from_day_ahead(day_ahead, region):
    """The Agile price, with the VAT of the day, for each day-ahead price."""
    multiplier, adder = IMPORT_FACTORS[region]
    index = day_ahead.index
    price = multiplier * day_ahead.to_numpy(dtype=float) + adder * is_peak(index) + _stepped(SHIFTS, index)
    return pd.Series(np.minimum(price, CAP) * (1 + _stepped(VAT, index)), index=index, name="agile")
