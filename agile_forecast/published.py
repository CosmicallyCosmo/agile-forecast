"""What the files of prices say, for `files`, which writes them, and for the alerts, which read them.

It imports none of the libraries of the forecast, so that the alerts take little memory.
"""

import json
import math
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import NamedTuple
from zoneinfo import ZoneInfo

VERSION = 1
LONDON = ZoneInfo("Europe/London")
MINUTE, HOUR, HALF_HOUR = 60, 3600, 1800
# As in prices.py, which needs those libraries.
REGIONS = tuple("ABCDEFGHJKLMNP")

# What the site compares: src/data/catalogue.ts there. One that is missing here costs its visitors a request each.
CATALOGUE = (
    ("AGILE-", None),
    ("GO-VAR-", None),
    ("VAR-", None),
    ("SILVER-", None),
    ("OE-FIX-12M-", None),
    ("OE-FIX-18M-", None),
    ("GO-FIX-12M-", None),
    ("IOG-SMB-VAR-", r"^(?!.*\bMax\b)"),
    ("IOG-SMB-VAR-", r"\bMax\b"),
    ("IOG-SMB-FIX-12M-", None),
    (r"COSY-\d", None),
    ("COSY-FIX-12M-", None),
    ("SNUG-", None),
    ("FLUX-IMPORT-", None),
    ("INTELLI-FLUX-IMPORT-", None),
    ("SCOOT-FIX-", None),
)
# TRACKER_BEFORE there.
ALSO = ("SILVER-25-09-02",)


# ------------------------------------------------------------ time, as in the site's src/domain/publishing.ts


class Publishing(NamedTuple):
    """When a supplier's prices for tomorrow are looked for: from what time in London, and how often until 23:00."""

    hour: int
    minute: int
    every: int


OCTOPUS = Publishing(15, 30, 5 * MINUTE)
# EDF goes by the auction that is out at about 10:00. On 29 December 2026 its prices came between 10:17 and 11:09.
EDF = Publishing(10, 0, 10 * MINUTE)


def day_of(moment):
    return datetime.fromtimestamp(moment, LONDON).date()


def on_day(day, hour=0, minute=0):
    return int(datetime(day.year, day.month, day.day, hour, minute, tzinfo=LONDON).timestamp())


def midnight(now, days=0):
    return on_day(day_of(now) + timedelta(days=days))


def opens(now, by):
    return on_day(day_of(now), by.hour, by.minute)


def out_until(now, by=OCTOPUS):
    """The end of what should be out by now. Agile's prices stop at 23:00, and so do EDF's."""
    return on_day(day_of(now) + timedelta(days=now >= opens(now, by)), 23)


def ask_again_at(asked, by=OCTOPUS):
    """When to look again for prices that should be out and were not: often while they may come, and else each hour."""
    if asked < opens(asked, by):
        return min(asked + HOUR, opens(asked, by))
    return asked + (by.every if asked < on_day(day_of(asked), 23) else HOUR)


def seconds(text):
    return None if text is None else int(datetime.fromisoformat(text).timestamp())


# ------------------------------------------------------------ prices


def ends(series):
    """When its last price does."""
    if "halfHours" in series:
        return series["start"] + HALF_HOUR * len(series["halfHours"])
    end = series["rows"][-1][1]
    return math.inf if end is None else end


def wanted(products):
    """The newest version of each tariff the site compares, as (product, kind of price)."""
    codes = []
    for code, name in CATALOGUE:
        found = [each for each in products if re.match(code, each["code"]) and (name is None or re.search(name, each["display_name"]))]
        # The last of equals, as the site has it.
        codes += [max(enumerate(found), key=lambda each: (seconds(each[1]["available_from"]) or 0, each[0]))[1]["code"]] if found else []
    if codes:
        codes += [code for code in ALSO if code not in codes]
    return [
        (code, kind)
        for code in codes
        for kind in (("day-unit-rates", "night-unit-rates") if code.startswith("IOG-") else ("standard-unit-rates",)) + ("standing-charges",)
    ]


# ------------------------------------------------------------ files


def read(path, *parts):
    """A file as it was written, or None if there is none that can be used."""
    try:
        content = json.loads(Path(path).read_text())
        return content if content["version"] == VERSION and all(part in content for part in parts) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def read_region(folder, region):
    file = read(Path(folder) / f"{region}.json", "made", "products", "tariffs", "months")
    try:
        # Whatever is looked up in it later is there, or it is made again.
        file["products"]["checked"] + file["made"], wanted(file["products"]["list"]), file["months"].items()
        for kinds in file["tariffs"].values():
            for series in kinds.values():
                series["from"] + series["checked"] + ends(series)
        return file
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        return None


def agile(file):
    """The half hours of the newest Agile in a region's file, or None."""
    code = next((code for code, _ in wanted(file["products"]["list"]) if code.startswith("AGILE-")), None) if file else None
    series = file["tariffs"].get(code, {}).get("standard-unit-rates") if code else None
    return series if series and ends(series) < math.inf else None


def half_hours(series):
    """(start, price with VAT) of each."""
    if "halfHours" in series:
        return [(series["start"] + HALF_HOUR * index, price) for index, price in enumerate(series["halfHours"])]
    return [(start, price) for begins, end, price, _ in series["rows"] for start in range(begins, end, HALF_HOUR)]
