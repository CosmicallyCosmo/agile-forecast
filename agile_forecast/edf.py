"""The prices of EDF's FreePhase Dynamic, in one file for the alerts: prices/edf.json, which freephase.py reads.

It is a part of `files`, and works as Octopus's prices do there, but earlier: from 10:00 one region is asked about every
ten minutes, a different one each time, until tomorrow's prices are out, and then the rest are fetched. After that one
region is read again each hour, in case EDF makes more hours free, or fewer, than it first said. It has a client of its own, so whatever happens at EDF leaves Octopus's files alone. The site does not read this file.
"""

import json
import logging
import re
import time
from pathlib import Path

from . import files, freephase, published
from .files import PAUSE, FileError, GivenUp, Octopus, pack
from .output import write_json
from .published import HALF_HOUR, HOUR, MINUTE, REGIONS, VERSION, ends, half_hours, midnight, seconds

EDF = "https://api.edfgb-kraken.energy/v1"
# As in the site's src/data/catalogue.ts. EDF also lists versions for its own tests.
CODE = re.compile(r"EDF_FREEPHASE_DYNAMIC_\d+M_V\d+_HH")
RATES = "standard-unit-rates"
# The least there can be from the start of yesterday on.
HALF_HOURS = 46
# One with the multiplier that free_hours.py goes by. Where it is higher, a band can cost a little that is free there.
FREE_HOURS_REGION = "G"


def out_until(now):
    return published.out_until(now, published.EDF)


def due(series, now):
    return files.due(series, now, published.EDF)


def _newest(client, now):
    found = [row for rows, _ in client.pages("products/", available_at=_stamp(midnight(now)), page_size=100) for row in rows if row["direction"] == "IMPORT" and CODE.fullmatch(row["code"])]
    if not found:
        raise FileError("FreePhase Dynamic is not on sale")
    return max(enumerate(found), key=lambda each: (seconds(each[1]["available_from"]) or 0, each[0]))[1]["code"]


def _stamp(moment):
    return time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime(moment))


def _region(client, product, region, before, now):
    """A region's prices from the start of yesterday on."""
    since = midnight(now, -1)
    prices, _ = client.prices(region, product, RATES, since, midnight(now, 2))
    series = pack([price for price in prices if price[0] >= since])
    if "halfHours" not in series or len(series["halfHours"]) < HALF_HOURS or min(series["halfHours"]) < 0:
        raise FileError("EDF sent something other than half hours from 0p up")
    if before and ends(series) < min(ends(before), out_until(now)):
        raise FileError("EDF sent fewer prices than before")
    return {"checked": now, **series}


def _changed(before, after):
    now = dict(half_hours(after))
    return any(now.get(start, price) != price for start, price in half_hours(before))


def write_edf(public, api=EDF, now=None, pause=PAUSE):
    """Gives a list of what went wrong. Whatever fails stays as it was."""
    now, folder, client, problems = int(now or time.time()), Path(public) / "prices", Octopus(api, pause, tries=1, timeout=10), []
    held = freephase.read(folder)
    file = held or {"version": VERSION, "made": 0, "product": None, "listed": 0, "regions": {}}
    regions = dict(file["regions"])
    product, listed = file["product"], file["listed"]

    def attempt(what, work):
        try:
            return work()
        except GivenUp:
            raise
        except Exception as error:
            problems.append(f"{what}: {error}")
            logging.warning("%s: %s", what, error, exc_info=not isinstance(error, FileError))
            return None

    def update(region):
        """Whether it now has all that should be out. None if it failed."""
        found = attempt(f"FreePhase Dynamic in {region}", lambda: _region(client, product, region, regions.get(region), now))
        if found:
            regions[region] = found
            return ends(found) >= out_until(now)
        return None

    try:
        # Whatever is late is looked for at every run, and what failed at the first of each hour.
        full = held is None or now % HOUR < 5 * MINUTE
        if full and listed < midnight(now) and (newest := attempt("EDF's products", lambda: _newest(client, now))):
            if newest != product:
                # Another version has other prices. Those of the old one stay until the new one's are here.
                regions = {region: {**series, "checked": 0} for region, series in regions.items()}
            product, listed = newest, now
        late = [region for region, series in regions.items() if series["checked"] >= midnight(now) and due(series, now)]
        if late:
            first = late[now // published.EDF.every % len(late)]
            out = update(first)
            if out or any(ends(series) >= out_until(now) for series in regions.values()):
                for region in late:
                    if region != first:
                        update(region)
            elif out is False:
                for region in late:
                    regions[region] = {**regions[region], "checked": now}
        for region in REGIONS if full and product else ():
            if region not in late and due(regions.get(region), now):
                update(region)
        # Hours are free in every region or in none, so a change in one is looked for in the rest.
        before = regions.get(FREE_HOURS_REGION)
        if full and before and midnight(now) <= before["checked"] < now and update(FREE_HOURS_REGION) is not None and _changed(before, regions[FREE_HOURS_REGION]):
            logging.warning("EDF has changed prices that it had published")
            for region in [region for region in regions if region != FREE_HOURS_REGION and regions[region]["checked"] < now]:
                # Those that fail are tried again in the next hour.
                regions[region] = {**regions[region], "checked": 0}
                update(region)
    except GivenUp as error:
        problems.append(f"EDF: {error}")
        logging.error("EDF: %s", error)
    made = {**file, "product": product, "listed": listed, "regions": regions}
    if regions and made != held:
        write_json(folder / freephase.NAME, {**made, "made": now})
    logging.info("Asked EDF %d times, with %d problems", client.asked, len(problems))
    return problems


def charged_for(public):
    """Half hours that free_hours.py says are free and EDF charges for. One is enough to show that EDF has changed its formula.

    The other way round says nothing: EDF gives away more than its formula does.
    """
    prices = dict(freephase.half_hours(public, FREE_HOURS_REGION) or ())
    try:
        days = json.loads((Path(public) / "forecast" / "free-hours.json").read_text())["days"]
        spells = [spell for day in days if day["settled"] for spell in day["free"]]
        return [start for since, until in spells for start in range(since, until, HALF_HOUR) if prices.get(start, 0) >= freephase.NOTHING]
    except (OSError, ValueError, KeyError, TypeError):
        return []


def state(public, now):
    """For health.py, as a warning only: which regions lack prices that should be out, and whether EDF still goes by the formula."""
    file = freephase.read(Path(public) / "prices")
    if not file:
        return {"problem": "There are no prices of EDF's yet"}
    behind = [region for region in REGIONS if due(file["regions"].get(region), now - 20 * MINUTE)]
    charged = charged_for(public)
    found = {"product": file["product"], "behind": behind}
    return {**found, "problem": f"EDF charges from {_stamp(charged[0])}, which its formula says is free. Check FACTORS and SHIFT in freephase.py and free_hours.py"} if charged else found
