"""`alerts-send`: tells who asked for it, on their device, when Agile is going to be below their price.

It reads the files that `files` and `update` write, and asks Octopus nothing.
There are two kinds of message:

- "prices", at most one a day, when new prices are out. It says when they are
  below, and which later days may be by the forecast.
- "soon", before a published spell below starts, by as long as they chose.

At night nothing is sent. What was due then is worked out again in the morning.
The site shows these messages with public/sw-prices.js in its repository.
"""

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
from datetime import datetime, timedelta
from pathlib import Path

from . import webpush
from .published import HALF_HOUR, HOUR, LONDON, MINUTE, agile, day_of, ends, half_hours, midnight, on_day, out_until, read_region, seconds
from .subscribers import Subscribers

QUIET_FROM, QUIET_UNTIL = 23, 7
# The site hides an older one too.
FORECAST_OLD = 12 * HOUR
# A run comes up to five minutes after it could tell of what is so far off.
BETWEEN_RUNS = 5 * MINUTE
APART = 2 * HOUR
SPELLS_NAMED = 3
# The last day the forecast is trusted with, counted from today: see "How far to trust the forecast" in README.md.
FORECAST_DAYS = 3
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


def known_until(public, region, now):
    """The end of the prices the site shows. If they cannot be read, it is now: better told twice than not at all."""
    series = agile(read_region(Path(public) / "prices", region))
    return ends(series) if series else now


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


def forecast_words(days, lows, below):
    """No hours: a forecast of a day after tomorrow is too rough for them."""
    names, lowest = [f"{day:%A}" for day in days], min(days, key=lows.get)
    on = f" on {lowest:%A}" if len(days) > 1 else ""
    # Without this, a forecast that is not below looks like a mistake.
    but = ", but cheap days often come out cheaper" if round(lows[lowest], 1) >= below else ""
    out = "the day before," if len(days) > 1 else f"on {days[0] - timedelta(days=1):%A}"
    return f"{listed(names)} might drop below {pence(below)}", f"Forecast low {pence(lows[lowest])}{on}{but}. Real prices {out} after 4pm."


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


def soon(subscriber, region, now):
    """A message for the published spell that is about to start, and its mark, or None."""
    found = region.below(subscriber.below) if subscriber.soon else []
    for before, spell in zip([None, *found], found):
        if now <= spell.start <= now + subscriber.soon * MINUTE + BETWEEN_RUNS and spell.start > subscriber.told_soon and not (before and spell.start - before.end < APART):
            tomorrow = lambda moment: " tomorrow" if moment > on_day(day_of(spell.start) + timedelta(days=1), QUIET_UNTIL) else ""
            # It may go on in prices that are not out yet.
            until = f"{'at least ' if spell.end == region.end else ''}{clock(spell.end)}{tomorrow(spell.end)}"
            body = f"Until {until}. {cheapest(spell.lowest, subscriber.below, clock(spell.at) + tomorrow(spell.at))}"
            message = Message(f"Agile drops below {pence(subscriber.below)} at {clock(spell.start)}", body, "/", "soon", spell.start - now + 5 * MINUTE, "high")
            return message, {"told_soon": spell.start}
    return None


def due(subscriber, region, now):
    return [each for each in (soon(subscriber, region, now), daily(subscriber, region, now)) if each]


# ------------------------------------------------------------ a run


def quiet(now):
    return not QUIET_UNTIL <= datetime.fromtimestamp(now, LONDON).hour < QUIET_FROM


class Run:
    def __init__(self, public, subscribers, key, now, connect, limit):
        self.public, self.subscribers, self.key, self.now, self.connect = public, subscribers, key, now, connect
        self.ends = time.monotonic() + min(limit, on_day(day_of(now), QUIET_FROM) - now)
        self.regions, self.counts = {}, Counter()
        # By host, and not by service: anyone can give an address on a host that does not exist, which may only stop itself.
        self.in_a_row, self.lock = Counter(), threading.Lock()
        self.cannot_write = None

    def count(self, what):
        with self.lock:
            self.counts[what] += 1

    def due(self, subscriber):
        return due(subscriber, self.regions[subscriber.region], self.now)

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
            # Read again, as they may have changed their mind since the run began. A region that nobody had then waits.
            subscriber = self.subscribers.find(endpoint)
            for message, marks in self.due(subscriber) if subscriber and subscriber.region in self.regions else ():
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
                if subscriber.region not in self.regions:
                    self.regions[subscriber.region] = Region(self.public, subscriber.region, self.now)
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
    ran(alerts, now)
    logging.info("Alerts: %s", ", ".join(f"{count} {what}" for what, count in sorted(counts.items())) or "nothing to send")
    return counts
