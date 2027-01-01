"""`alerts-send`: tells who asked for it, on their device, when Agile is going to be below their price, or when electricity is free on EDF's FreePhase.

It reads the files that `files` and `update` write, and asks Octopus nothing.
There are two kinds of message about Agile:

- "prices", at most one a day, when new prices are out. It says when they are
  below, and which later days may be by the forecast.
- "soon", before a published spell below starts, by as long as they chose.

For EDF's FreePhase it goes by two sources in turn. Around midday
`free-hours.json` has the free hours worked out from the hourly auction, which
a message calls "expected". EDF's own prices, which come out between late
morning and about 16:00, take their place, or come first: whoever was told
hears only of what is new, or of hours that are not free after all. Alerts about
FreePhase Dynamic are also about prices below theirs, and those about Static
only about free hours. The chance of free hours changes with every update, so
days that may have some can also come in a message of their own, "likely", which
does not take the place of "prices" on a device.

At night nothing is sent. What was due then is worked out again in the morning.
The site shows these messages with public/sw-prices.js in its repository.
"""

import copy
import fcntl
import itertools
import json
import logging
import os
import sqlite3
import threading
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

from . import freephase, webpush
from .freephase import NOTHING
from .published import EDF, HALF_HOUR, HOUR, LONDON, MINUTE, agile, day_of, ends, half_hours, midnight, on_day, out_until, read, read_region, seconds
from .subscribers import AGILE, Subscribers

QUIET_FROM, QUIET_UNTIL = 23, 7
# The site hides an older one too.
FORECAST_OLD = 12 * HOUR
# A run comes up to five minutes after it could tell of what is so far off.
BETWEEN_RUNS = 5 * MINUTE
APART = 2 * HOUR
SPELLS_NAMED = 3
# The last day the forecast is trusted with, counted from today: see "How far to trust the forecast" in README.md.
FORECAST_DAYS = 3
# From what chance of free hours a day is worth a message.
LIKELY = 0.5
FREE_PAGE = "/edf-free-electricity"
# How long a push service keeps a message for a device that is off, unless the message is about a certain time.
KEPT = 4 * HOUR

AT_ONCE = 16
# For all of a run, in seconds: the next one starts five minutes later. It goes on with whoever is left.
LIMIT = 210
# Whoever cannot be reached is tried at every run for so long, and then once an hour.
TRY_OFTEN = HOUR // 2
# So many failures of one host in a row, and the rest of its subscribers wait for the next run.
FAILURES = 10


@dataclass(frozen=True)
class Message:
    title: str
    body: str
    url: str
    tag: str
    ttl: int
    urgency: str = "normal"
    # When `url` is no longer the page about it, and the site opens the home page instead.
    until: int | None = None

    def payload(self):
        return {"title": self.title, "body": self.body, "url": self.url, "tag": self.tag} | ({"until": self.until} if self.until else {})


@dataclass(frozen=True)
class Spell:
    """Half hours in a row that are below, and the first of the lowest of them."""

    start: int
    end: int
    lowest: float
    at: int


def spells(prices, below):
    found = []
    for start, price in prices:
        if price >= below:
            continue
        last = found.pop() if found and found[-1].end == start else Spell(start, start, price, start)
        lowest, at = (price, start) if price < last.lowest else (last.lowest, last.at)
        found.append(Spell(last.start, start + HALF_HOUR, lowest, at))
    return found


class Region:
    """Its prices from late yesterday on, and each day's lowest forecast."""

    def __init__(self, public, region, now):
        series = agile(read_region(Path(public) / "prices", region))
        self.end = ends(series) if series else 0
        self.prices = [each for each in half_hours(series) if each[0] >= midnight(now) - 3 * HOUR] if series else []
        self.forecast = forecast_lows(public, region, now)
        self.spells = {}

    def below(self, below):
        if below not in self.spells:
            self.spells[below] = spells(self.prices, below)
        return self.spells[below]


class FreePhase:
    """What is known of EDF's FreePhase from yesterday on, and what is forecast.

    `prices` are Dynamic's in this region up to `published`, and from there to `known` 0 for each half hour that is
    free by the auction. That is the same in every region, but for a band that comes to next to nothing.
    `settled` are EDF's days that the auction has settled.
    """

    def __init__(self, public, region, now):
        self.prices = [each for each in freephase.half_hours(public, region) or [] if each[0] >= midnight(now, -1)]
        self.published = self.prices[-1][0] + HALF_HOUR if self.prices else 0
        self.known, self.settled, self.chances, self.lows = self.published, set(), {}, {}
        self.read_free_hours(public, now)
        self.read_forecast(public, region, now)

    def read_free_hours(self, public, now):
        file = read(Path(public) / "forecast" / "free-hours.json", "made", "days")
        free = []
        try:
            fresh, days = abs(now - file["made"]) <= FORECAST_OLD, list(file["days"])
        except TypeError:
            return
        for entry in days:
            # One that is not right leaves the others as they are.
            try:
                day = date.fromisoformat(entry["day"])
                if entry["settled"]:
                    free += [start for first, last in entry["free"] for start in range(first, last, HALF_HOUR)]
                    self.known = max(self.known, on_day(day, 23))
                    self.settled.add(day)
                elif fresh:
                    self.chances[day] = float(entry["chance"])
            except (ValueError, KeyError, TypeError):
                logging.warning("A day of free-hours.json is not right: %s", entry)
        self.prices += [(start, 0) for start in sorted(free) if start >= self.published]

    def ahead(self, now):
        return [each for each in self.prices if each[0] + HALF_HOUR > now]

    def told(self, subscriber):
        """The same, for someone who was told of EDF's prices up to later than are here now, as when a region's went missing.

        The auction does not overrule those: in that time what they were told stays.
        """
        if subscriber.told_until <= self.published:
            return self
        found = copy.copy(self)
        found.published = subscriber.told_until
        found.known = max(self.known, found.published)
        kept = [(start, 0) for start in half_hours_of(subscriber.told_free) if self.published <= start < found.published]
        found.prices = sorted([each for each in self.prices if not self.published <= each[0] < found.published] + kept)
        return found

    def likely(self, now):
        """The days soon that may have free hours, and are not known yet."""
        today = day_of(now)
        known = day_of(self.known - 1) if self.known else today
        return [day for day, chance in sorted(self.chances.items()) if chance >= LIKELY and max(known, today) < day <= today + timedelta(days=FORECAST_DAYS)]

    def read_forecast(self, public, region, now):
        try:
            made, prices = freephase.forecast(public, region)
        except (OSError, ValueError, KeyError, TypeError):
            return
        if now - made <= FORECAST_OLD:
            for start, price, *_ in prices:
                day = freephase.edf_day(start)
                self.lows[day] = min(price, self.lows.get(day, price))


def may_go_below(price, below):
    """Whether a day with this lowest forecast is worth a message. On cheap days the forecast is too high, the more so the cheaper they are."""
    return price < max(below, 3 + 0.7 * below)


def forecast_lows(public, region, now):
    try:
        [forecast] = json.loads((Path(public) / "forecast" / f"{region}.json").read_text())
        if now - seconds(forecast["created_at"]) > FORECAST_OLD:
            return {}
        lows = {}
        for price in forecast["prices"]:
            day = day_of(seconds(price["date_time"]))
            lows[day] = min(lows.get(day, price["agile_pred"]), price["agile_pred"])
        return lows
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def shown(public, region, tariff, now):
    """What the site shows, as the marks of someone who joins now: they have seen it."""
    if tariff == AGILE:
        series = agile(read_region(Path(public) / "prices", region))
        # If the prices cannot be read: better told twice than not at all.
        return {"told_until": ends(series) if series else now, "told_free": [], "told_days": []}
    edf = FreePhase(public, region, now)
    return {"told_until": edf.published or now, "told_free": in_a_row(free_of(edf.ahead(now))), "told_days": [f"{day} free" for day in edf.likely(now)]}


# ------------------------------------------------------------ words
#
# Kept short: a phone shows a line or two of the body. The title has the news.


def pence(price):
    price = round(price, 1)
    return ("\u2212" if price < 0 else "") + f"{abs(price):.1f}".removesuffix(".0") + "p"


def low(price, below):
    """A price that is below, also when it no longer looks it once rounded."""
    return f"just below {pence(below)}" if round(price, 1) >= below else pence(price)


def clock(moment):
    at = datetime.fromtimestamp(moment, LONDON)
    # An hour in October comes twice.
    twice = at.replace(fold=0).utcoffset() != at.replace(fold=1).utcoffset()
    return ("midnight" if (at.hour, at.minute) == (0, 0) else at.strftime("%H:%M")) + (f" {at.tzname()}" if twice else "")


def listed(words):
    return " and ".join([", ".join(words[:-1]), words[-1]] if len(words) > 1 else words)


def cheapest(price, below, at):
    return f"Lowest {low(price, below)} at {at}."


def label(moment, today):
    """The day by its name and not as "tomorrow": the message may be read, or only arrive, once that has come."""
    return f"on {day_of(moment):%A}" if day_of(moment) > today else "tonight" if moment >= on_day(today, 23) else "today"


def runs_into_tomorrow(spell, today):
    """Past the night, that is: 23:00 to 02:30 is only tonight."""
    return day_of(spell.start) == today and spell.end > on_day(today + timedelta(days=1), QUIET_UNTIL)


def times(found, today, labelled):
    """Such as "13:00 to 15:30 and 20:00 to 21:00", or with the day of each."""
    items = []
    for spell in found[:SPELLS_NAMED]:
        if runs_into_tomorrow(spell, today):
            items.append((f"{clock(spell.start)} {label(spell.start, today)} to {clock(spell.end)} {label(spell.end, today)}", ""))
        else:
            items.append((f"{clock(spell.start)} to {clock(spell.end)}", label(spell.start, today)))
    if rest := found[SPELLS_NAMED:]:
        days = {label(spell.start, today) for spell in rest}
        items.append((f"{len(rest)} more times" if len(rest) > 1 else "once more", days.pop() if len(days) == 1 else ""))
    if not labelled:
        return listed([text for text, _ in items])
    groups = [(day, [text for text, _ in each]) for day, each in itertools.groupby(items, key=lambda item: item[1])]
    said = [f"{listed(texts)} {day}".rstrip() for day, texts in groups]
    return ", and ".join([", ".join(said[:-1]), said[-1]]) if len(said) > 1 and len(said) < len(items) else listed(said)


def published_words(found, new, below, today):
    """The title and body about new half hours, of which those in `found` are below."""
    days = []
    for spell in found:
        days += [label(spell.start, today)] + [label(spell.end, today)] * runs_into_tomorrow(spell, today)
    days, tomorrow = list(dict.fromkeys(days)), today + timedelta(days=1)
    if "today" not in days and any(spell.start <= on_day(tomorrow) and spell.end >= on_day(tomorrow, 23) for spell in found):
        verb, when = "stays", f"all day on {tomorrow:%A}"
    elif days == ["today"] and (found[0].start, found[0].end) == (new[0][0], new[-1][0] + HALF_HOUR):
        verb, when = "stays", "for the rest of today"
    else:
        verb, when = "drops", listed(days)
    lowest, labelled = min(found, key=lambda spell: spell.lowest), len(days) > 1
    at = clock(lowest.at) + (f" {label(lowest.at, today)}" if labelled else "")
    return f"Agile {verb} below {pence(below)} {when}", f"From {times(found, today, labelled)}. {cheapest(lowest.lowest, below, at)}"


def forecast_words(days, lows, below, out_at="after 4pm"):
    """No hours: a forecast of a day after tomorrow is too rough for them."""
    names, lowest = [f"{day:%A}" for day in days], min(days, key=lows.get)
    on = f" on {lowest:%A}" if len(days) > 1 else ""
    # Without this, a forecast that is not below looks like a mistake.
    but = ", but cheap days often come out cheaper" if round(lows[lowest], 1) >= below else ""
    out = "the day before," if len(days) > 1 else f"on {days[0] - timedelta(days=1):%A}"
    return f"{listed(names)} might drop below {pence(below)}", f"Forecast low {pence(lows[lowest])}{on}{but}. Real prices {out} {out_at}."


def paid_back(tariff):
    """On Static the price stays as it is."""
    return " EDF credits it to your bill." if tariff == "freephaseStatic" else ""


# EDF's day begins at 23:00 and its nights are the likeliest to be free. A message may be read in the morning after,
# when "tonight" would be another night, so everything about EDF names its day.


def starts(moment):
    """Midnight as a start belongs to the day that begins."""
    return f"{day_of(moment):%A} {clock(moment).replace('midnight', '00:00')}"


def day_times(found):
    """Such as "Thursday 23:00 to Friday 06:00 and Friday 13:00 to 15:00"."""
    items, before = [], None
    for spell in found[:SPELLS_NAMED]:
        first, last = day_of(spell.start), day_of(spell.end - 1)
        start = starts(spell.start) if first != before else starts(spell.start).split(" ", 1)[1]
        items.append(f"{start} to {clock(spell.end) if first == last else f'{last:%A} {clock(spell.end)}'}")
        before = last if first == last else None
    if rest := len(found) - SPELLS_NAMED:
        items += [f"{rest} more times" if rest > 1 else "once more"] if rest > 0 else []
    return listed(items)


def day_names(found):
    """Such as "Thursday night and Friday"."""
    names = []
    for spell in found:
        day = day_of(spell.start)
        names.append(f"{day:%A} night" if spell.start >= on_day(day, 23) else f"{day:%A}")
        if spell.end > on_day(day + timedelta(days=1), QUIET_UNTIL):
            names.append(f"{day_of(spell.end - 1):%A}")
    return listed(list(dict.fromkeys(names)))


def by_whom(free, published, now):
    """What to add about free hours that EDF has not published."""
    if not free or free[-1].end <= published:
        return ""
    out = on_day(freephase.edf_day(free[-1].end - HALF_HOUR) - timedelta(days=1), 16)
    return ", by wholesale prices. " + (f"EDF publishes its own on {day_of(out):%A} by about 4pm" if now < out else "EDF\u2019s own may differ")


def free_words(free, tariff, published, now):
    expected = " expected" if free[-1].end > published else ""
    return f"Free electricity{expected} on {day_names(free)}", f"{day_times(free)} on EDF FreePhase{by_whom(free, published, now)}.{paid_back(tariff)}"


def freephase_words(found, free, below, all_day, published, now):
    """About prices of EDF's below theirs, of which some may be free. `all_day`: whether they are all of what is out."""
    lowest = min(found, key=lambda spell: spell.lowest)
    rest = f"Free: {day_times(free)}{by_whom(free, published, now)}." if free else f"Lowest {low(lowest.lowest, below)}, from {starts(lowest.at)}."
    verb, when = ("stays", f"all day on {freephase.edf_day(found[0].start):%A}") if all_day else ("drops", f"on {day_names(found)}")
    return f"EDF FreePhase {verb} below {pence(below)} {when}", f"{day_times(found)}. {rest}"


def lost_words(lost, tariff, published, told_until):
    if lost[-1].end <= told_until:
        return f"EDF has changed its prices: {day_times(lost)} {'is' if len(lost) == 1 else 'are'} no longer free."
    if lost[-1].end > published:
        return f"By wholesale prices, {day_times(lost)} no longer looks free."
    does = "won\u2019t credit" if tariff == "freephaseStatic" else "charges for"
    return f"EDF {does} {day_times(lost)}, which looked free by wholesale prices."


def likely_words(days, chances):
    names, likeliest = [f"{day:%A}" for day in days], max(days, key=chances.get)
    on = f" on {likeliest:%A}" if len(days) > 1 else ""
    starts_at = "EDF\u2019s days start at 11pm the night before" if len(days) > 1 else f"EDF\u2019s {names[0]} starts at 11pm on {days[0] - timedelta(days=1):%A}"
    return f"{listed(names)} might have free electricity", f"{chances[likeliest]:.0%} chance{on} from low wholesale prices, on EDF FreePhase. {starts_at}."


# ------------------------------------------------------------ what each subscriber is due


def daily(subscriber, region, now):
    """What new prices mean for them, as a message or None, and the marks to keep. None if there are no new prices."""
    if region.end < out_until(now) or region.end <= subscriber.told_until:
        return None
    today, day, below = day_of(now), day_of(region.end - 1), subscriber.below
    new = [(start, price) for start, price in region.prices if start >= subscriber.told_until and start + HALF_HOUR > now]
    found = spells(new, below) if subscriber.published else []
    later = [
        each
        for each, price in sorted(region.forecast.items())
        if subscriber.forecast and max(day, today + timedelta(days=1)) < each <= today + timedelta(days=FORECAST_DAYS) and may_go_below(price, below) and each.isoformat() not in subscriber.told_days
    ]
    # Those that are out by now are done with.
    told = sorted({each for each in subscriber.told_days if each > day.isoformat()} | {each.isoformat() for each in later})
    marks = {"told_until": region.end, "told_days": told}

    if found:
        title, body = published_words(found, new, below, today)
        if later:
            body += f" Maybe {listed([f'{each:%A}' for each in later])} too, by the forecast."
        page = {"url": "/"} if title.endswith("today") else {"url": "/tomorrow", "until": midnight(now, 1)}
        return Message(title, body, tag="prices", ttl=found[:SPELLS_NAMED][-1].end - now, **page), marks
    if later:
        return Message(*forecast_words(later, region.forecast, below), "/", "prices", KEPT), marks
    return None, marks


def about_to_start(subscriber, before, spell, now):
    return now <= spell.start <= now + subscriber.soon * MINUTE + BETWEEN_RUNS and spell.start > subscriber.told_soon and not (before and spell.start - before.end < APART)


def tomorrow(moment, spell):
    return " tomorrow" if moment > on_day(day_of(spell.start) + timedelta(days=1), QUIET_UNTIL) else ""


def until(spell, known):
    """It may go on in what is not out yet."""
    return f"{'at least ' if spell.end == known else ''}{clock(spell.end)}{tomorrow(spell.end, spell)}"


def soon(subscriber, region, now):
    """A message for the published spell that is about to start, and its mark, or None."""
    found = region.below(subscriber.below) if subscriber.soon else []
    for before, spell in zip([None, *found], found):
        if about_to_start(subscriber, before, spell, now):
            body = f"Until {until(spell, region.end)}. {cheapest(spell.lowest, subscriber.below, clock(spell.at) + tomorrow(spell.at, spell))}"
            message = Message(f"Agile drops below {pence(subscriber.below)} at {clock(spell.start)}", body, "/", "soon", spell.start - now + 5 * MINUTE, "high")
            return message, {"told_soon": spell.start}
    return None


def threshold(subscriber):
    """Below what a price of EDF's is worth a message."""
    return max(subscriber.below, NOTHING) if subscriber.tariff == "freephaseDynamic" else NOTHING


def half_hours_of(told):
    return {start for since, until in told for start in range(since, until, HALF_HOUR)}


def in_a_row(half_hours):
    return [[spell.start, spell.end] for spell in spells([(start, 0) for start in sorted(half_hours)], 1)]


def free_of(prices):
    return {start for start, price in prices if price < NOTHING}


def news(subscriber, edf, new, lost, now):
    """The title, the body, the page and the end of what is new in EDF's days. All that is known of those is said, as the message takes the place of the last on a device."""
    days = {*map(freephase.edf_day, new | lost)}
    ahead = [each for each in edf.ahead(now) if freephase.edf_day(each[0]) in days]
    found, free, gone = spells(ahead, threshold(subscriber)), spells(ahead, NOTHING), spells([(start, 0) for start in sorted(lost)], 1)
    lost = lost_words(gone, subscriber.tariff, edf.published, subscriber.told_until) if gone else ""
    end = max(spell.end for spell in [*found[:SPELLS_NAMED], *free[:SPELLS_NAMED], *gone[:SPELLS_NAMED]])
    if gone and free:
        title = "Free hours have changed" if new & free_of(ahead) else "Fewer free hours"
        cheap = f" Below {pence(subscriber.below)}: {day_times(found)}." if found != free else ""
        body = f"Now {day_times(free)}{by_whom(free, edf.published, now)}. {lost}{cheap}{paid_back(subscriber.tariff)}"
        return f"{title} on {day_names(sorted([*free, *gone], key=lambda spell: spell.start) if title.startswith('Free') else gone)}", body, FREE_PAGE, end
    if not found:
        return f"Not free after all on {day_names(gone)}", lost, FREE_PAGE, end
    if found == free:
        return *free_words(free, subscriber.tariff, edf.published, now), FREE_PAGE, end
    all_day = len(days) == len(found) == 1 and len(ahead) * HALF_HOUR == found[0].end - found[0].start and found[0].end - found[0].start >= 20 * HOUR
    title, body = freephase_words(found, free, subscriber.below, all_day, edf.published, now)
    if gone:
        return f"Not free after all on {day_names(gone)}", f"{lost} Below {pence(subscriber.below)}: {body}", "/", end
    return title, body, "/", end


def daily_freephase(subscriber, edf, now):
    """As `daily`, for FreePhase."""
    edf, today, told = edf.told(subscriber), day_of(now), {start for start in half_hours_of(subscriber.told_free) if start + HALF_HOUR > now}
    free = free_of(edf.ahead(now))
    # Whether all of EDF's own prices that should be out are, and they were not told of them.
    out = edf.published > subscriber.told_until and edf.published >= out_until(now, EDF)
    below = {start for start, price in edf.ahead(now) if subscriber.told_until <= start < edf.published and price < threshold(subscriber)} if out else set()
    new = (free | below) - told
    # What is not known any more, as after a file that went back, stays told.
    lost = {start for start in told if start < edf.published or freephase.edf_day(start) in edf.settled} - free

    # Chances go up and down with the weather, so unlike prices they are looked at after every update.
    likely = [day for day in edf.likely(now) if f"{day} free" not in subscriber.told_days and day not in map(freephase.edf_day, told)] if subscriber.forecast else []
    known = day_of(max(edf.known, now) - 1)
    cheap = [
        day
        for day, price in sorted(edf.lows.items())
        # As for Agile, once a day. Without a price above 0p only free hours count.
        if out and subscriber.forecast and subscriber.tariff == "freephaseDynamic" and subscriber.below > 0
        if max(known, today + timedelta(days=1)) < day <= today + timedelta(days=FORECAST_DAYS) and may_go_below(price, subscriber.below)
        if day not in likely and not {f"{day}", f"{day} free"} & {*subscriber.told_days}
    ]
    if not (new or lost or out or likely):
        return None
    marks = {
        "told_free": in_a_row(free | (told - lost)),
        "told_days": sorted({each for each in subscriber.told_days if each[:10] > known.isoformat()} | {f"{day} free" for day in likely} | {f"{day}" for day in cheap}),
    } | ({"told_until": edf.published} if out else {})

    if subscriber.published and (new or lost):
        title, body, page, end = news(subscriber, edf, new, lost, now)
        for each, what in ((likely, "have free hours"), (cheap, f"drop below {pence(subscriber.below)}")):
            if each:
                body += f" {listed([f'{day:%A}' for day in each])} might {what} too."
        return Message(title, body, page, "prices", end - now), marks
    if likely:
        title, body = likely_words(likely, edf.chances)
        if cheap:
            body += f" {listed([f'{day:%A}' for day in cheap])} might drop below {pence(subscriber.below)}."
        return Message(title, body, FREE_PAGE, "likely", KEPT), marks
    if cheap:
        title, body = forecast_words(cheap, edf.lows, subscriber.below, "by about 4pm")
        return Message(f"EDF FreePhase: {title}", body, "/", "likely", KEPT), marks
    return None, marks


def soon_freephase(subscriber, edf, now):
    """As `soon`, for FreePhase. Free hours have a reminder of their own when they begin well into a spell below their price."""
    if not subscriber.soon:
        return None
    edf = edf.told(subscriber)
    below, free = spells(edf.prices, threshold(subscriber)), spells(edf.prices, NOTHING)

    def said(what, spell, body, page):
        return Message(f"{what} {clock(spell.start)}", body, page, "soon", spell.start - now + 5 * MINUTE, "high"), {"told_soon": spell.start}

    def source(spell):
        return ", by wholesale prices" if spell.end > edf.published else ""

    for before, spell in zip([None, *below], below):
        if spell not in free and about_to_start(subscriber, before, spell, now):
            inside = [each for each in free if spell.start <= each.start < spell.end]
            # EDF's prices may stay low past the last that are out, and what is free by the auction alone past the last it settled.
            ends = until(spell, edf.known if inside and inside[-1].end == spell.end else edf.published)
            rest = f"Free: {day_times(inside)}{source(inside[-1])}." if inside else cheapest(spell.lowest, subscriber.below, clock(spell.at) + tomorrow(spell.at, spell))
            return said(f"EDF FreePhase drops below {pence(subscriber.below)} at", spell, f"Until {ends}. {rest}", "/")
    for before, spell in zip([None, *free], free):
        around = next(each for each in below if each.start <= spell.start < each.end)
        just_told = around != spell and subscriber.told_soon == around.start and spell.start - around.start < APART
        if not just_told and about_to_start(subscriber, before, spell, now):
            expected = " expected" if source(spell) else ""
            return said(f"Free electricity{expected} from", spell, f"Until {until(spell, edf.known)}, on EDF FreePhase{source(spell)}.{paid_back(subscriber.tariff)}", FREE_PAGE)
    return None


def due(subscriber, known, now):
    """`known` is a `Region`, or a `FreePhase` for alerts about EDF."""
    kinds = (soon, daily) if subscriber.tariff == AGILE else (soon_freephase, daily_freephase)
    return [each for kind in kinds if (each := kind(subscriber, known, now))]


# ------------------------------------------------------------ a run


def quiet(now):
    return not QUIET_UNTIL <= datetime.fromtimestamp(now, LONDON).hour < QUIET_FROM


def source(subscriber):
    """Whose prices they asked about, and where. EDF's two have their free hours in common."""
    return subscriber.region, subscriber.tariff == AGILE


class Run:
    def __init__(self, public, subscribers, key, now, connect, limit):
        self.public, self.subscribers, self.key, self.now, self.connect = public, subscribers, key, now, connect
        self.ends = time.monotonic() + min(limit, on_day(day_of(now), QUIET_FROM) - now)
        self.sources, self.counts = {}, Counter()
        # By host, and not by service: anyone can give an address on a host that does not exist, which may only stop itself.
        self.in_a_row, self.lock = Counter(), threading.Lock()
        self.cannot_write = None

    def count(self, what):
        with self.lock:
            self.counts[what] += 1

    def due(self, subscriber):
        return due(subscriber, self.sources[source(subscriber)], self.now)

    def broke(self, error):
        """For what nobody thought of. The journal gets where it happened, but not the error's own words, which may name an address."""
        what = f"broke ({type(error).__name__})"
        self.count(what)
        if self.counts[what] == 1:
            logging.error("%s\n%s", what, "".join(traceback.format_tb(error.__traceback__)))

    def send(self, subscriber, message):
        """Whether the push service took it."""
        try:
            host = webpush.split(subscriber.endpoint)[0]
        except ValueError:
            return self.failed(subscriber, "an address that is no longer allowed")
        if self.in_a_row[host] >= FAILURES:
            self.count("left for the next run")
            return False
        address = (subscriber.endpoint, subscriber.p256dh, subscriber.auth)
        try:
            webpush.send(self.key, *address, message.payload(), message.tag, message.ttl, message.urgency, self.now, self.connect)
        except webpush.Failed as error:
            if error.status in (404, 410):
                self.subscribers.delete(subscriber.endpoint)
                self.count("gone")
                return False
            with self.lock:
                self.in_a_row[host] += 1
            return self.failed(subscriber, error.status or "no answer")
        self.count("sent")
        with self.lock:
            self.in_a_row[host] = 0
        return True

    def failed(self, subscriber, why):
        self.count(f"failed ({why})")
        # When nobody at all can be reached, the fault is here: such as a wrong clock, or another key.
        if self.subscribers.failed(subscriber.endpoint, self.now, may_give_up=self.counts["sent"] > 0):
            self.count("given up")
        return False

    def tell(self, endpoint):
        if time.monotonic() >= self.ends:
            return self.count("left for the next run")
        try:
            # Read again, as they may have changed their mind since the run began. A region or tariff that nobody had then waits.
            subscriber = self.subscribers.find(endpoint)
            for message, marks in self.due(subscriber) if subscriber and source(subscriber) in self.sources else ():
                if message and not self.send(subscriber, message):
                    return
                self.subscribers.tell([(subscriber, marks)])
                if message and subscriber.failing_since is not None:
                    self.subscribers.worked(endpoint)
        except sqlite3.Error as error:
            # What cannot be noted as told would be told again at each run, so nobody else is.
            self.cannot_write, self.ends = error, 0
        except Exception as error:
            self.broke(error)

    def all(self):
        nothing_to_say, waiting = [], []
        for subscriber in self.subscribers.all():
            try:
                if (key := source(subscriber)) not in self.sources:
                    self.sources[key] = (Region if subscriber.tariff == AGILE else FreePhase)(self.public, subscriber.region, self.now)
                due = self.due(subscriber)
            except Exception as error:
                self.broke(error)
                continue
            if any(message for message, _ in due):
                if subscriber.failing_since is not None and not try_again(self.now - subscriber.failing_since):
                    continue
                # What starts soon goes first, and who has failed before goes last.
                waiting.append((due[0][0] is None or due[0][0].tag != "soon", subscriber.failing_since is not None, subscriber.endpoint))
            else:
                nothing_to_say += [(subscriber, marks) for _, marks in due]
        if nothing_to_say:
            self.subscribers.tell(nothing_to_say)
        with ThreadPoolExecutor(AT_ONCE) as threads:
            list(threads.map(self.tell, [endpoint for *_, endpoint in sorted(waiting)]))
        if self.cannot_write:
            raise self.cannot_write


def try_again(failing_for):
    return failing_for < TRY_OFTEN or failing_for % HOUR < BETWEEN_RUNS


def key_path(alerts):
    return Path(alerts).with_name("alerts-key.pem")


def server_key(alerts, subscribers):
    return webpush.server_key(key_path(alerts), may_make=subscribers.count() == 0)


def ran_path(alerts):
    """Its time says when a run last came to its end. Anyone may see it: health.py is another user."""
    return Path(alerts).with_name("last-run")


def ran(alerts, now):
    path = ran_path(alerts)
    path.touch()
    path.chmod(0o644)
    os.utime(path, (now, now))


def tally_path(alerts):
    """How many subscribers there are, and what all runs so far have counted. Numbers only, for anyone: summary.py is another user."""
    return Path(alerts).with_name("tally.json")


def tally(alerts, subscribers, counts):
    """Adds a run to the tally. Only the summary reads it, so a run goes on without it."""
    path = tally_path(alerts)
    try:
        so_far = Counter(json.loads(path.read_text())["counts"]) + counts
    except (OSError, ValueError, LookupError, TypeError):
        so_far = counts
    partial = path.with_name(f".{path.name}.partial")
    try:
        partial.write_text(json.dumps({"subscribers": subscribers, "counts": so_far}))
        partial.chmod(0o644)
        os.replace(partial, path)
    except OSError as error:
        logging.warning("The tally was not written (%s)", type(error).__name__)


def send_alerts(public, alerts, now=None, connect=webpush.connect, limit=LIMIT):
    """One run. What it counts is for the journal, which names nobody."""
    now = int(now or time.time())
    with open(os.open(Path(alerts).with_name("alerts.lock"), os.O_RDWR | os.O_CREAT, 0o600), "w") as only_one:
        try:
            fcntl.flock(only_one, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            logging.warning("Another run has not ended yet")
            return Counter()
        with closing(Subscribers(alerts)) as subscribers:
            counts = Counter()
            if not quiet(now):
                run = Run(public, subscribers, server_key(alerts, subscribers), now, connect, limit)
                run.all()
                counts = run.counts
            subscribers.tidy()
            tally(alerts, subscribers.count(), counts)
    ran(alerts, now)
    logging.info("Alerts: %s", ", ".join(f"{count} {what}" for what, count in sorted(counts.items())) or "nothing to send")
    return counts
