"""`alerts-serve`: where the site says who wants alerts, and which.

    GET    /alerts/key    this server's public key, for the browser to subscribe with
    PUT    /alerts        a subscription, its region, tariff, threshold and choices. A new one is sent a first message
    POST   /alerts/find   what is kept for an endpoint
    DELETE /alerts        forgets an endpoint

It listens on this machine only, behind nginx, which lets only the site's own
pages in and limits each visitor. An endpoint is a secret: it comes in the body,
never in the address, and nothing is logged.
"""

import functools
import json
import logging
import threading
import time
import traceback
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import webpush
from .alerts import pence, server_key, shown
from .published import REGIONS
from .subscribers import AGILE, MOST, TARIFFS, Full, Subscribers

PORT = 8091
LARGEST = 4096
HIGHEST = 100
CHOICES = ("published", "forecast")
# How many minutes before it starts, or 0 for not at all.
SOON = (0, 15, 30, 60, 120)
# The first message, which shows a visitor that alerts reach the device. Only an address
# that a push service takes it for is kept, so made-up ones cannot fill the file.
WELCOME = "on"
WELCOME_KEPT = 5 * 60
# How many are sent at a time, and how long, in seconds, one waits for its turn and for each answer.
AT_ONCE, TIMEOUT = 8, 5
METHODS = {"/alerts/key": ("GET",), "/alerts": ("PUT", "DELETE"), "/alerts/find": ("POST",)}


class Refused(Exception):
    """What was sent will not do."""

    def __init__(self, status):
        super().__init__(status)
        self.status = status


def _no_constant(_):
    raise ValueError("NaN and Infinity are not JSON")


def parse(body):
    try:
        found = json.loads(body, parse_constant=_no_constant)
    except (ValueError, RecursionError):
        raise Refused(400) from None
    if not isinstance(found, dict):
        raise Refused(400)
    return found


def subscription(found):
    """The endpoint and the browser's keys, once they have been checked."""
    try:
        endpoint, p256dh, auth = found["endpoint"], found["keys"]["p256dh"], found["keys"]["auth"]
        webpush.split(endpoint)
        webpush.browser_key(p256dh)
        webpush.browser_secret(auth)
    except (KeyError, TypeError, ValueError):
        raise Refused(400) from None
    return endpoint, p256dh, auth


def settings(found):
    region, below, choices = found.get("region"), found.get("below"), {name: found.get(name) for name in CHOICES}
    if not isinstance(region, str) or region not in REGIONS or not all(isinstance(choice, bool) for choice in choices.values()):
        raise Refused(400)
    # The site from before there was a choice does not say, and a browser may still have that one.
    tariff = found.get("tariff")
    if "tariff" in found and (not isinstance(tariff, str) or tariff not in TARIFFS):
        raise Refused(400)
    soon = found.get("soon")
    if isinstance(soon, bool) or not isinstance(soon, int) or soon not in SOON:
        raise Refused(400)
    # An infinite number, or one that is not a number, is not within it either.
    if isinstance(below, bool) or not isinstance(below, int | float) or not abs(below) <= HIGHEST or round(below, 1) != below:
        raise Refused(400)
    return {"region": region, "tariff": tariff, "below": below + 0.0, **choices, "soon": soon}


class Handler(BaseHTTPRequestHandler):
    server_version, sys_version = "alerts", ""
    # For each wait on the other side, which is nginx.
    timeout = 10

    def log_message(self, *_):
        pass

    def answer(self, status, content=None, **headers):
        body = b"" if content is None else json.dumps(content).encode()
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name.replace("_", "-"), value)
        self.send_header("Cache-Control", "no-store")
        if body:
            self.send_header("Content-Type", "application/json")
        if status != 204:
            self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def body(self):
        length = self.headers.get("Content-Length", "")
        if "Transfer-Encoding" in self.headers or not (length.isascii() and length.isdigit()):
            raise Refused(411)
        if len(length) > 9 or int(length) > LARGEST:
            raise Refused(413)
        found = self.rfile.read(int(length))
        if len(found) < int(length):
            raise Refused(400)
        return parse(found)

    def handle_one(self):
        try:
            allowed = METHODS.get(self.path)
            if allowed is None:
                raise Refused(404)
            if self.command == "OPTIONS":
                # nginx adds whose pages may.
                return self.answer(204, Access_Control_Allow_Methods=", ".join(allowed), Access_Control_Allow_Headers="Content-Type", Access_Control_Max_Age="86400")
            if self.command not in allowed:
                raise Refused(405)
            getattr(self, {"GET": "key", "PUT": "put", "POST": "find", "DELETE": "delete"}[self.command])()
        except Refused as refused:
            self.answer(refused.status)
        except Full:
            logging.error("There is no room for another subscriber")
            self.answer(503)
        except OSError:
            # Whoever asked has gone, or took too long.
            self.close_connection = True
        except Exception as error:
            # Where it happened, but not the error's own words, which may name an address.
            logging.error("%s\n%s", type(error).__name__, "".join(traceback.format_tb(error.__traceback__)))
            self.answer(500)

    do_GET = do_PUT = do_POST = do_DELETE = do_OPTIONS = handle_one

    def key(self):
        self.answer(200, {"key": self.server.key})

    def put(self):
        found = self.body()
        address, wanted = subscription(found.get("subscription")), settings(found)
        before = self.server.subscribers.find(address[0])
        wanted["tariff"] = wanted["tariff"] or (before.tariff if before else AGILE)
        if before is None:
            self.welcome(address, wanted)
        self.server.subscribers.put(*address, wanted, shown(self.server.public, wanted["region"], wanted["tariff"], int(time.time())))
        self.answer(204)

    def welcome(self, address, wanted):
        if self.server.subscribers.count() >= MOST:
            raise Full
        if not self.server.turns.acquire(timeout=TIMEOUT):
            raise Refused(503)
        try:
            title, when = ("Price alerts are on", f"Agile is going to drop below {pence(wanted['below'])}") if wanted["tariff"] == AGILE else ("EDF FreePhase alerts are on", "electricity is going to be free" + (f" or below {pence(wanted['below'])}" if wanted["tariff"] == "freephaseDynamic" and wanted["below"] > 0 else ""))
            message = {"title": title, "body": f"We\u2019ll let you know when {when}.", "url": "/", "tag": WELCOME}
            webpush.send(self.server.private, *address, message, WELCOME, WELCOME_KEPT, "high", int(time.time()), self.server.connect)
        except webpush.Failed as failed:
            # It is not a gateway's fault when the push service does not know the address.
            raise Refused(422 if failed.status and failed.status < 500 and failed.status != 429 else 503) from None
        finally:
            self.server.turns.release()

    def endpoint(self):
        """The one asked about, or None if it is not one that could be kept."""
        endpoint = self.body().get("endpoint")
        if not isinstance(endpoint, str):
            raise Refused(400)
        try:
            webpush.split(endpoint)
        except ValueError:
            return None
        return endpoint

    def find(self):
        endpoint = self.endpoint()
        found = endpoint and self.server.subscribers.find(endpoint)
        if not found:
            raise Refused(404)
        self.answer(200, found.settings())

    def delete(self):
        if endpoint := self.endpoint():
            self.server.subscribers.delete(endpoint)
        self.answer(204)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # How many may wait for their turn. The usual five are too few when many ask at the same moment.
    request_queue_size = 128

    def __init__(self, public, alerts, subscribers, port=PORT, connect=functools.partial(webpush.connect, timeout=TIMEOUT)):
        self.public, self.subscribers, self.connect = public, subscribers, connect
        self.private = server_key(alerts, subscribers)
        self.key = webpush.encode(webpush.point(self.private))
        self.turns = threading.BoundedSemaphore(AT_ONCE)
        super().__init__(("127.0.0.1", port), Handler)

    def handle_error(self, request, client_address):
        # The usual one prints the error whole.
        logging.error("A request broke off")


def serve(public, alerts, port=PORT):
    with closing(Subscribers(alerts)) as subscribers, Server(public, alerts, subscribers, port) as server:
        logging.info("Listening on 127.0.0.1:%d", port)
        server.serve_forever()
