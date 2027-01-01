"""`summary`: an email to whoever runs the server, on how it is and how much the site is used.

It reads what the other programs keep and writes none of it anywhere else:
health.py's file, record.py's files, compare.py's log and the tally of
alerts.py. It asks nobody anything but the mail server, and that only to send
one message to one address. The message has counts and ages: never a
subscriber's address or keys, which this cannot read, and never what gas costs.

What it needs to send comes from the environment. SUMMARY_SMTP_USER and
SUMMARY_TO have to be there, and the token, as SUMMARY_SMTP_TOKEN or as
systemd's credential `summary-smtp-token`. Without SUMMARY_SMTP_HOST and
SUMMARY_SMTP_PORT it is Proton's server, and without SUMMARY_FROM it is from
the user. All it keeps is the tally at the last message, to say what changed.
"""

import json
import logging
import os
import smtplib
import ssl
import traceback
from dataclasses import dataclass, field
from email.message import EmailMessage
from email.utils import format_datetime, getaddresses, make_msgid
from pathlib import Path

import pandas as pd

from . import compare, metrics
from .alerts import tally_path
from .prices import LONDON

# Proton's, for sending with a token: https://proton.me/support/smtp-submission
HOST, PORT = "smtp.protonmail.ch", 587
# For each wait on the mail server, in seconds.
TIMEOUT = 30
CREDENTIAL = "summary-smtp-token"
# How far back the forecast is judged.
RECENT = pd.Timedelta("7D")
# health runs every quarter of an hour. A report older than this says nothing of now.
HEALTH_OLD = pd.Timedelta("1h")
# The parts of health.py's report, as they are named here.
PARTS = {"prices": "prices", "files": "price files", "forecast": "forecast", "free_hours": "free hours", "model": "model", "why": "reasons for the price", "alerts": "alerts", "kept": "tables kept for tests"}
# compare.py's names, of which the last is the prices of a week before, as a forecast.
FORECASTERS = ("ours", "AgilePredict", "last week")


class SummaryError(Exception):
    """The message was not sent."""


# ------------------------------------------------------------ words


def several(count, what):
    return f"{count} {what}{'' if count == 1 else 's'}"


def age(length):
    """A length of time, as roughly as it matters."""
    minutes = length.total_seconds() / 60
    if minutes < 90:
        return several(round(minutes), "minute")
    return f"{minutes / 60:.1f} hours" if minutes < 48 * 60 else several(round(minutes / 1440), "day")


def clock(moment):
    return f"{moment.tz_convert(LONDON):%H:%M on %A}"


def read(path):
    """A file of JSON, or None when it is not there or not whole."""
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


# ------------------------------------------------------------ health


def checked(report, now):
    return now - pd.Timestamp(report["checked_at"])


def wrong(report, now):
    """What needs looking at. The judgement is health.py's: all this adds is that an old report says nothing of now."""
    if not isinstance(report, dict) or "checked_at" not in report:
        return ["health check"]
    names = [PARTS.get(name, name) for name, part in report.items() if isinstance(part, dict) and part.get("ok") is False]
    if not report.get("ok") and not names:
        names = ["health"]
    return ["health check"] * (checked(report, now) > HEALTH_OLD) + names


def aged(part, now, verb):
    """Such as "made 2.1 hours ago", and what is wrong with that."""
    if not part.get("at"):
        return part.get("problem", "nothing is known")
    words = f"{verb} {age(now - pd.Timestamp(part['at']))} ago"
    return words if part["ok"] else f"{words}. {part.get('problem', 'That is too old.')}"


def prices_words(part):
    if not part.get("at"):
        return part.get("problem", "nothing is known")
    end = pd.Timestamp(part["at"]) + pd.Timedelta("30min")
    return f"{'out until' if part['ok'] else 'ran out at'} {clock(end)}"


def files_words(part, now):
    if part["ok"]:
        return "up to date"
    return f"{part['behind']} behind, the first being {part['first'][0]}" if part.get("first") else aged(part, now, "written")


def alerts_words(part, now):
    if part is None:
        return "not checked"
    if not part["at"]:
        return "alerts-send has not run"
    return f"last ran {age(now - pd.Timestamp(part['at']))} ago" + ("" if part["ok"] else ", which is too long")


def inputs_words(inputs, since):
    """What the last forecast went without, and how old the gas price is: its age, and never the price."""
    if "problem" in inputs:
        return [f"Inputs: {inputs['problem']}"]
    hours = inputs.get("gas_age_hours")
    gas = "none yet" if hours is None else f"{age(pd.Timedelta(hours=hours) + since)} old"
    return [f"Gas price: {gas}", "Last forecast went without: " + (", ".join(inputs["missing"]) or "nothing")]


def edf_words(part):
    if part is None:
        return "not checked"
    late = f"late in {several(len(part['behind']), 'region')}" if part.get("behind") else "up to date"
    return part.get("problem") or late


def health_words(report, now):
    if not isinstance(report, dict) or "checked_at" not in report:
        return ["There is no report: agile-health has written none that can be read."]
    since = checked(report, now)
    return [
        f"Checked {age(since)} ago" + (", so what follows is old." if since > HEALTH_OLD else "."),
        f"Prices: {prices_words(report['prices'])}",
        f"Price files: {files_words(report['files'], now)}",
        f"Forecast: {aged(report['forecast'], now, 'made')}",
        f"Free hours: {aged(report['free_hours'], now, 'made')}",
        f"Model: {aged(report['model'], now, 'trained')}",
        f"Reasons for the price: {aged(report['why'], now, 'updated')}",
        *inputs_words(report["inputs"], since),
        f"EDF's prices: {edf_words(report.get('edf'))}",
        f"Alerts: {alerts_words(report.get('alerts'), now)}",
    ]


# ------------------------------------------------------------ how good the forecast was


def record_table(folder, now):
    """A row for each half hour of each forecast in record.py's files of the last days, as metrics.py takes them."""
    today = now.tz_convert(LONDON).tz_localize(None).normalize()
    first = f"{today - RECENT:%Y-%m-%d}"
    parts = []
    for month in sorted({first[:7], f"{today:%Y-%m}"}):
        for day, found in ((read(Path(folder) / f"{month}.json") or {}).get("days") or {}).items():
            if day < first:
                continue
            for ahead, said in found["ahead"].items():
                columns = {"actual": found["real"], "ours": said["price"], "ours_low": said["low"], "ours_high": said["high"]}
                parts.append(pd.DataFrame({"day": day, "hours_ahead": 24 * (int(ahead) - 1), **columns}))
    return pd.concat(parts) if parts else pd.DataFrame()


def against_real(public, now):
    table = record_table(Path(public) / "record", now)
    if table.empty:
        return ["No record yet of the forecast beside real prices."]
    errors = metrics.by_days_ahead(table, ["ours"])["ours MAE"].drop("all")
    lines = [
        f"Against real prices, {several(table['day'].nunique(), 'day')}, wholesale in GBP/MWh:",
        "Mean error by days ahead: " + ", ".join(f"{days}: {error:.1f}" for days, error in errors.items()),
    ]
    next_day = table[table["hours_ahead"] == 0]
    if len(next_day):
        bias, inside = metrics.bias(next_day, ["ours"])["ours"], metrics.coverage(next_day, ["ours"])["ours"]
        lines.append(f"A day ahead: {abs(bias):.1f} too {'dear' if bias > 0 else 'cheap'} on average, {inside:.0%} inside the band")
    return lines


def beside(values, key="{}"):
    """Such as "ours 1.20, AgilePredict 1.31, last week 2.40"."""
    return ", ".join(f"{who} {values[key.format(who)]:.2f}" for who in FORECASTERS)


def beside_agilepredict(log, now):
    """What both predicted of the same half hours, before the auction had settled them."""
    # compare.py makes a log that is not there, and this only reads.
    if not Path(log).exists():
        return ["No log yet of AgilePredict's forecasts."]
    table = compare.joined(log)
    table = table[~table["settled"] & (table["start"] >= now - RECENT)]
    if table.empty:
        return ["Nothing to compare with AgilePredict yet."]
    lines = [
        f"Beside AgilePredict and last week's prices, {several(table['run'].nunique(), 'forecast')}, region {compare.REGION} in p/kWh:",
        f"Mean error: {beside(metrics.by_days_ahead(table, list(FORECASTERS)).loc['all'], '{} MAE')}",
    ]
    windows = metrics.cost_of_window(table, list(FORECASTERS))
    if len(windows):
        lines.append(f"Extra cost of the three hours picked: {beside(windows[list(FORECASTERS)].mean())}")
    return lines


def quality_words(public, log, now):
    return against_real(public, now) + beside_agilepredict(log, now)


# ------------------------------------------------------------ the site


def counted(tally):
    """Of all that alerts-send counts, what says something of the subscribers."""
    counts = tally["counts"]
    failed = sum(count for what, count in counts.items() if what.startswith("failed"))
    return {"sent": counts.get("sent", 0), "failed": failed, "gone": counts.get("gone", 0) + counts.get("given up", 0)}


def site_words(tally, before, now):
    if tally is None:
        return ["No tally yet: alerts-send writes one at each run."]
    subscribers, counts = tally["subscribers"], counted(tally)
    if before is None:
        lines = [f"Alert subscribers: {subscribers}", f"Alerts sent so far: {counts['sent']}"]
        return lines + ["This is the first summary, so there is no change to tell of."]
    # A tally that began again is lower than it was, and counts from nothing.
    earlier = counted(before)
    new = {what: count - earlier[what] if count >= earlier[what] else count for what, count in counts.items()}
    change = subscribers - before["subscribers"]
    since = f"since the last summary, {age(now - pd.Timestamp(before['at'], unit='s', tz='UTC'))} ago"
    lines = [f"Alert subscribers: {subscribers} ({f'{change:+d}' if change else 'no change'} {since})", f"Alerts sent since: {new['sent']}"]
    lines += [f"Alerts that failed: {new['failed']}"] * bool(new["failed"])
    return lines + [f"Subscribers let go, as their address no longer works: {new['gone']}"] * bool(new["gone"])


# ------------------------------------------------------------ the message


def part(title, make, *given):
    """A part of the message. One that cannot be made says so, and the rest is still sent."""
    try:
        lines = make(*given)
    except Exception as error:
        # Where it happened, but not the error's own words, which may hold what the message must not.
        logging.error("%s: %s\n%s", title, type(error).__name__, "".join(traceback.format_tb(error.__traceback__)))
        lines = [f"This part could not be made ({type(error).__name__})."]
    return "\n".join([title, *lines])


def compose(public, log, tally, before, now):
    """The subject and the text."""
    report = read(Path(public) / "health.json")
    names = wrong(report, now)
    state = f"needs looking at: {', '.join(names)}" if names else "all well"
    parts = [
        f"{state[0].upper()}{state[1:]}.",
        part("Health", health_words, report, now),
        part("Forecast", quality_words, public, log, now),
        part("Site", site_words, tally, before, now),
    ]
    return f"Agile forecast: {state}", "\n\n".join(parts) + "\n"


def letter(subject, text, sender, to, now):
    message = EmailMessage()
    message["Subject"] = subject
    # A dry run may have neither.
    for name, address in (("From", sender), ("To", to)):
        if one_address(address):
            message[name] = address
    message["Date"] = format_datetime(now.to_pydatetime())
    # Not this machine's name, which the usual one has.
    message["Message-ID"] = make_msgid(domain=(one_address(sender) or "@localhost").rpartition("@")[2])
    # So that nothing answers it by itself.
    message["Auto-Submitted"] = "auto-generated"
    # Seven bits for what is plain, so that any server takes it as it is.
    message.set_content(text, cte="7bit" if text.isascii() else "quoted-printable")
    return message


def shown(message):
    return "\n".join(f"{name}: {value}" for name, value in message.items()) + "\n\n" + message.get_content()


# ------------------------------------------------------------ sending


@dataclass(frozen=True)
class Settings:
    host: str
    port: int
    # Not shown, so that they cannot end up in a log.
    user: str = field(repr=False)
    token: str = field(repr=False)
    sender: str = field(repr=False)
    to: str = field(repr=False)


def credential(environ):
    """What LoadCredential= of systemd gives, which only this program's user can read."""
    try:
        return (Path(environ["CREDENTIALS_DIRECTORY"]) / CREDENTIAL).read_text().strip()
    except (KeyError, OSError):
        return ""


def one_address(value):
    """The address in a setting that has to name one. The setting's own words go in no error."""
    found = getaddresses([value])
    if "\n" in value or "\r" in value or len(found) != 1 or "@" not in found[0][1]:
        return None
    return found[0][1]


def settings(environ):
    user, to = environ.get("SUMMARY_SMTP_USER", ""), environ.get("SUMMARY_TO", "")
    token = environ.get("SUMMARY_SMTP_TOKEN") or credential(environ)
    missing = [name for name, value in (("SUMMARY_SMTP_USER", user), ("SUMMARY_SMTP_TOKEN", token), ("SUMMARY_TO", to)) if not value]
    if missing:
        raise SummaryError(f"Not set: {', '.join(missing)}")
    sender = environ.get("SUMMARY_FROM") or user
    for name, value in (("SUMMARY_FROM" if environ.get("SUMMARY_FROM") else "SUMMARY_SMTP_USER", sender), ("SUMMARY_TO", to)):
        if not one_address(value):
            raise SummaryError(f"{name} has to be one address")
    try:
        port = int(environ.get("SUMMARY_SMTP_PORT") or PORT)
    except ValueError:
        raise SummaryError("SUMMARY_SMTP_PORT has to be a number") from None
    return Settings(environ.get("SUMMARY_SMTP_HOST") or HOST, port, user, token, sender, to)


def trust():
    """The usual authorities, and the name has to be the server's."""
    return ssl.create_default_context()


def send(message, wanted):
    """Once, to the one address, and only over a connection whose certificate was checked."""
    try:
        with smtplib.SMTP(wanted.host, wanted.port, timeout=TIMEOUT) as server:
            # A server that offers no TLS is refused here, before it is told the token.
            server.starttls(context=trust())
            server.login(wanted.user, wanted.token)
            server.send_message(message, one_address(wanted.sender), [one_address(wanted.to)])
    except OSError as error:
        # smtplib's errors are of this kind too. Not their own words, which may name an address.
        code = getattr(error, "smtp_code", None)
        raise SummaryError(f"The summary was not sent: {type(error).__name__}{f' {code}' if code else ''}") from None


def remember(state, tally, now):
    """The tally as it was at this message, for the next one to tell the change from."""
    path = Path(state)
    partial = path.with_name(f".{path.name}.partial")
    partial.write_text(json.dumps({"at": int(now.timestamp()), **tally}))
    os.replace(partial, path)


def send_summary(public, alerts, log, state, dry_run=False, now=None, environ=os.environ):
    now = now or pd.Timestamp.now(tz="UTC").floor("s")
    wanted = None if dry_run else settings(environ)
    tally, before = read(tally_path(alerts)), read(state)
    subject, text = compose(public, log, tally, before, now)
    if dry_run:
        print(shown(letter(subject, text, environ.get("SUMMARY_FROM") or environ.get("SUMMARY_SMTP_USER", ""), environ.get("SUMMARY_TO", ""), now)))
        return
    send(letter(subject, text, wanted.sender, wanted.to, now), wanted)
    logging.info("The summary was sent")
    if tally:
        remember(state, tally, now)
