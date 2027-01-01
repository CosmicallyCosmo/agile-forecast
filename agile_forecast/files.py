"""`files`: the prices a visit to the site needs, ready made, so that it asks once and not once for each tariff.

For each region there is a file of what is current, and one for each of the last
twelve months, whose prices do not change any more and whose name does if they do:

    prices/A.json                    the tariffs on sale, their prices and the forecast
    prices/A-2026-11-1f2e3d4c.json   the half hours of November, and other prices that change within a day

It needs no model, and keeps nothing but the files themselves. The site checks
all that is in them, and asks Octopus for what they lack: see src/octopus/files.ts
there, which has to change with the shape of these. All times are in seconds.
"""

import hashlib
import json
import logging
import math
import re
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from . import sources
from .output import write_json
from .prices import REGIONS
from .published import HALF_HOUR, HOUR, LONDON, MINUTE, OCTOPUS, VERSION, ask_again_at, day_of, ends, midnight, on_day, out_until, read, read_region, seconds, wanted

# The first day of the site's history of prices. Tariffs with few prices since then are given whole.
FIRST = int(datetime(2024, 10, 1, tzinfo=LONDON).timestamp())
FEW = 100
DAYS_BEFORE = 14
MONTHS = 12
# Prices have never been near these, in pence a kWh or a day.
MOST = 500
# As in health.py.
FORECAST_OLD = 8 * HOUR
# Between requests, and how many may fail in a row before the rest is left for the next run.
PAUSE = 0.25
FAILURES = 5
# In these hours only the first run asks Octopus. The others look for EDF's prices.
EDF_ONLY = range(10, 15)


class FileError(Exception):
    """Prices that are not fit to be given out."""


class GivenUp(Exception):
    """Octopus is not answering."""


# ------------------------------------------------------------ time, as in the site's src/domain/publishing.ts


def finished_months(now):
    """The last twelve, newest first, each as its name, start and end."""
    first, months = day_of(now).replace(day=1), []
    for _ in range(MONTHS):
        before = (first - timedelta(days=1)).replace(day=1)
        months.append((before.isoformat()[:7], on_day(before), on_day(first)))
        first = before
    return months


def current_since(now):
    """Two weeks back, or the start of the month, before which the months' own files have them."""
    return min(midnight(now, -DAYS_BEFORE), on_day(day_of(now).replace(day=1)))


# ------------------------------------------------------------ Octopus


def _iso(moment):
    return datetime.fromtimestamp(moment, UTC).strftime("%Y-%m-%dT%H:%MZ")


class Octopus:
    """Asks one thing at a time, and stops when nothing gets through."""

    def __init__(self, api=sources.OCTOPUS, pause=PAUSE, tries=2, timeout=30):
        self.api, self.pause, self.tries, self.timeout, self.asked, self.failed = api, pause, tries, timeout, 0, 0

    def pages(self, path, **params):
        """Each page's rows, and whether there are more."""
        page = 1
        while True:
            if self.failed >= FAILURES:
                raise GivenUp(f"{self.failed} requests failed in a row")
            time.sleep(self.pause)
            self.asked += 1
            try:
                answer = sources.get_json(f"{self.api}/{path}", {**params, "page": page}, tries=self.tries, timeout=self.timeout)
                rows, more = [*answer["results"]], answer["next"] is not None
            except (sources.SourceError, KeyError, TypeError) as error:
                # What it does not have is an answer, and says nothing of the rest.
                self.failed = 0 if getattr(error, "status", None) == 404 else self.failed + 1
                raise FileError(str(error)) from error
            self.failed = 0
            yield rows, more
            if not more:
                return
            page += 1

    def products(self, now):
        rows = [row for page, _ in self.pages("products/", available_at=_iso(midnight(now))) for row in page]
        names = ("code", "display_name", "direction", "available_from", "available_to")
        # The site knows which way they go, and picks from the import ones.
        found = [{name: row[name] for name in names} for row in rows if row["direction"] == "IMPORT"]
        if not wanted(found):
            raise FileError("None of the tariffs the site knows is on sale")
        return found

    def prices(self, region, product, kind, since, until, enough=None):
        """Prices in force in [since, until), and whether they are all there are. It may stop once it has those from `enough` on."""
        found, more = [], False
        for rows, more in self.pages(
            f"products/{product}/electricity-tariffs/E-1R-{product}-{region}/{kind}/", period_from=_iso(since), period_to=_iso(until), page_size=1500
        ):
            found += rows
            if enough is not None and found and (seconds(found[-1]["valid_from"]) or 0) <= enough:
                break
        return tidy(found), not more


# ------------------------------------------------------------ prices


def tidy(rows):
    """One [start, end, with VAT, without] for each time, oldest first. Where the way of paying matters, direct debit's."""
    rank = lambda method: 0 if method == "DIRECT_DEBIT" else 1 if method is None else 2
    best = {}
    try:
        for row in rows:
            start = seconds(row["valid_from"]) or 0
            if start not in best or rank(row.get("payment_method")) < rank(best[start].get("payment_method")):
                best[start] = row
        prices = [[start, seconds(row["valid_to"]), row["value_inc_vat"], row["value_exc_vat"]] for start, row in sorted(best.items())]
        for start, end, *pence in prices:
            if (end is not None and end <= start) or not all(math.isfinite(price) and abs(price) <= MOST for price in pence):
                raise FileError(f"An impossible price at {_iso(start)}")
    except (KeyError, TypeError, ValueError) as error:
        raise FileError(f"Prices in an unexpected shape: {error!r}") from error
    if not prices:
        raise FileError("There were no prices")
    for (_, end, *_), (start, *_) in zip(prices, prices[1:]):
        if end is None or end != start:
            raise FileError(f"The prices do not follow each other at {_iso(start)}")
    return prices


def first_price(product, prices, since):
    """When the tariff began, if that is after `since`. Only a new one has none before: a code ends in about the day it began."""
    first, code = prices[0][0], re.search(r"-(\d\d)-(\d\d)-(\d\d)$", product)
    if first <= since:
        return None
    if code and first > on_day(date(2000 + int(code[1]), int(code[2]), int(code[3])) + timedelta(days=1)):
        raise FileError(f"Octopus left out the prices before {_iso(first)}")
    return first


def pack(prices):
    """Half hours as a list of prices with VAT, which is all the site uses of them."""
    if len(prices) > 1 and all(end == start + HALF_HOUR for start, end, *_ in prices):
        return {"start": prices[0][0], "halfHours": [with_vat for _, _, with_vat, _ in prices]}
    return {"rows": prices}


def due(series, now, by=OCTOPUS):
    """Whether there may be something new: each day, and often while prices that should be out are not."""
    if series is None or series["checked"] < midnight(now):
        return True
    # A minute early will do, as runs do not start on the second.
    return ends(series) < out_until(now, by) and now >= ask_again_at(series["checked"], by) - MINUTE


# ------------------------------------------------------------ files


def read_month(folder, region, month, mark):
    return read(month_path(folder, region, month, mark), "tariffs")


def month_path(folder, region, month, mark):
    return Path(folder) / f"{region}-{month}-{mark}.json"


def _forecast(public, region, now):
    try:
        forecast = json.loads((Path(public) / "forecast" / f"{region}.json").read_text())
        return forecast if now - seconds(forecast[0]["created_at"]) <= FORECAST_OLD else None
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return None


class Writer:
    def __init__(self, public, octopus, now):
        self.public, self.folder, self.octopus, self.now = Path(public), Path(public) / "prices", octopus, now
        self.files = {region: read_region(self.folder, region) for region in REGIONS}
        self.problems = []

    def attempt(self, what, work):
        """Whatever fails is left as it was, and does not stop the rest, also when it fails in a way nobody thought of."""
        try:
            return work()
        except GivenUp:
            raise
        except Exception as error:
            self.problems.append(f"{what}: {error}")
            logging.warning("%s: %s", what, error, exc_info=not isinstance(error, FileError))
            return None

    def series(self, region, product, kind):
        return self.files[region]["tariffs"].get(product, {}).get(kind)

    def update(self, region, product, kind):
        """Fetches one tariff's prices of one kind in a region. Whether it now has all that should be out."""

        def work():
            before, since = self.series(region, product, kind), current_since(self.now)
            whole = before is None or before["from"] <= FIRST
            prices, complete = self.octopus.prices(region, product, kind, FIRST if whole else since, midnight(self.now, 2), since)
            if not (whole and complete and len(prices) <= FEW):
                prices = [price for price in prices if price[1] is None or price[1] > since]
                if not prices:
                    raise FileError("Octopus sent no recent prices")
                whole = False
            made = {"from": FIRST if whole else since, "checked": self.now, **pack(prices)}
            if before and ends(made) < min(ends(before), out_until(self.now)):
                raise FileError("Octopus sent fewer prices than before")
            if began := first_price(product, prices, made["from"]) or (before or {}).get("began"):
                made["began"] = began
            self.files[region]["tariffs"].setdefault(product, {})[kind] = made
            return ends(made) >= out_until(self.now)

        return self.attempt(f"{product} {kind} in {region}", work)

    def refresh_products(self):
        old = [region for region in REGIONS if not self.files[region] or self.files[region]["products"]["checked"] < midnight(self.now)]
        if not old:
            return
        found = self.attempt("The products", lambda: self.octopus.products(self.now))
        for region in old:
            if found:
                self.files[region] = self.files[region] or {"version": VERSION, "region": region, "made": 0, "tariffs": {}, "months": {}}
                self.files[region]["products"] = {"checked": self.now, "list": found}

    def refresh_late(self):
        """While prices are late in every region, one of them is asked about, a different one each time."""
        for product, kind in self.wanted:
            late = [region for region in self.regions if (series := self.series(region, product, kind)) and series["checked"] >= midnight(self.now) and due(series, self.now)]
            if not late:
                continue
            first = late[self.now // (5 * MINUTE) % len(late)]
            done = self.update(first, product, kind)
            for region in late:
                if region == first:
                    continue
                if done or len(late) < len(self.regions):
                    self.update(region, product, kind)
                elif done is not None:
                    self.series(region, product, kind)["checked"] = self.now

    def refresh_region(self, region):
        file = self.files[region]
        for product, kind in self.wanted:
            if due(self.series(region, product, kind), self.now):
                self.update(region, product, kind)
        # Those no longer on sale. The site asks Octopus itself for whoever is on one.
        codes = {product for product, _ in self.wanted}
        file["tariffs"] = {product: kinds for product, kinds in file["tariffs"].items() if product in codes}

    def refresh_months(self, region):
        """Fills in what the files of finished months lack: the last month, or a tariff that has become long."""
        file, months = self.files[region], finished_months(self.now)
        split = [(product, kind) for product, kind in self.wanted if (series := self.series(region, product, kind)) and series["from"] > FIRST]
        there = {name: read_month(self.folder, region, name, file["months"].get(name)) for name, _, _ in months}
        contents = {name: month["tariffs"] if month else {} for name, month in there.items()}
        kept = {name: file["months"][name] for name, month in there.items() if month}
        changed = set()
        for product, kind in split:
            series = self.series(region, product, kind)
            lacking = [each for each in months if kind not in contents[each[0]].get(product, {}) and each[2] > series.get("began", 0)]
            if not lacking:
                continue
            start, end = lacking[-1][1], lacking[0][2]

            def fetch():
                found = self.octopus.prices(region, product, kind, start, end)[0]
                return found, first_price(product, found, start)

            found, began = self.attempt(f"{product} {kind} in {region} before", fetch) or (None, None)
            if not found:
                continue
            if began:
                series["began"] = began
            for name, since, until in lacking:
                prices = [price for price in found if price[0] < until and (price[1] is None or price[1] > since)]
                if prices and prices[-1][1] is not None and prices[-1][1] >= until:
                    contents[name].setdefault(product, {})[kind] = pack(prices)
                    changed.add(name)
                elif until > found[0][0]:
                    self.problems.append(f"{product} {kind} in {region} is not whole in {name}")
        codes = {product for product, _ in split}
        for name in changed:
            content = {"version": VERSION, "region": region, "month": name, "tariffs": {product: kinds for product, kinds in contents[name].items() if product in codes}}
            kept[name] = hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()[:8]
            write_json(month_path(self.folder, region, name, kept[name]), content)
        file["months"] = {name: kept[name] for name, _, _ in months if name in kept}

    def write(self, region):
        file = self.files[region]
        file["forecast"] = _forecast(self.public, region, self.now)
        if not file["tariffs"] or {**file, "made": 0} == {**(read_region(self.folder, region) or {}), "made": 0}:
            return
        file["made"] = self.now
        write_json(self.folder / f"{region}.json", file)

    def tidy_up(self):
        """Old months stay for a day, for whoever has just read an older file that names them."""
        named = {month_path(self.folder, region, *each).name for region in self.regions for each in self.files[region]["months"].items()}
        for path in self.folder.glob("?-*.json"):
            if path.name[0] in self.regions and path.name not in named and time.time() - path.stat().st_mtime > 24 * HOUR:
                path.unlink()

    def ask(self):
        first = self.now % HOUR < 5 * MINUTE
        if not first and datetime.fromtimestamp(self.now, LONDON).hour in EDF_ONLY and any(self.files.values()):
            return
        # Every other run looks for late prices. All else is for the first of each hour, or of the day.
        full = first or any(not file or file["made"] < midnight(self.now) for file in self.files.values())
        try:
            self.refresh_products()
            self.regions = [region for region in REGIONS if self.files[region]]
            self.wanted = wanted(self.files[self.regions[0]]["products"]["list"]) if self.regions else []
            self.refresh_late()
            for step in (self.refresh_region, self.refresh_months) if full else ():
                for region in self.regions:
                    self.write(region)
                    step(region)
                    self.write(region)
        except GivenUp as error:
            self.problems.append(str(error))
            logging.error("%s", error)

    def run(self):
        self.ask()
        # Every run takes in a new forecast.
        self.regions = [region for region in REGIONS if self.files[region]]
        for region in self.regions:
            self.write(region)
        self.tidy_up()
        logging.info("Asked Octopus %d times, with %d problems", self.octopus.asked, len(self.problems))
        return self.problems


def write_files(public, api=sources.OCTOPUS, now=None, pause=PAUSE):
    return Writer(public, Octopus(api, pause), int(now or time.time())).run()


# ------------------------------------------------------------ health


def state(public, now):
    """For health.py: what has not been looked at when it should have been, with some time for a run to end."""
    folder, then, behind, made = Path(public) / "prices", now - 20 * MINUTE, [], []
    for region in REGIONS:
        file = read_region(folder, region)
        if not file:
            behind.append(f"{region}: no file")
            continue
        made.append(file["made"])
        if file["products"]["checked"] < midnight(then):
            behind.append(f"{region}: the products")
        for product, kind in wanted(file["products"]["list"]):
            series = file["tariffs"].get(product, {}).get(kind)
            if due(series, then):
                behind.append(f"{region}: {product} {kind}")
        missing = [name for name, _, _ in finished_months(then) if not (mark := file["months"].get(name)) or not month_path(folder, region, name, mark).exists()]
        behind += [f"{region}: {name}" for name in missing]
    return {"ok": not behind, "at": _iso(min(made)) if made else None, "behind": len(behind), "first": behind[:10]}
