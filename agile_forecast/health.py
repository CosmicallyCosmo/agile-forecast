"""`health`: how old everything the server gives out is. nginx serves it at /healthz, so it says nothing of what gas costs."""

import json
import sqlite3
import tarfile
from contextlib import closing
from pathlib import Path

import pandas as pd

from . import files, model, output, sources, why
from .alerts import ran_path
from .archive import Archive
from .prices import REFERENCE_REGION, REGIONS

# Runs are at most 7 hours apart, and the site hides a forecast at 12.
FORECAST_OLD = pd.Timedelta("8h")
# It is trained at every update, so an old one means that the training fails.
MODEL_OLD = pd.Timedelta("1D")
# It runs every five minutes, at night too, when it sends nothing.
ALERTS_OLD = pd.Timedelta("20min")
# It runs every half hour. The grid's sources can be away for a while.
WHY_OLD = pd.Timedelta("3h")


def _check(find, limit, now):
    """What `find` gives is a time. It is fine if it is no older than `limit`."""
    try:
        at = pd.Timestamp(find())
    except (OSError, ValueError, KeyError, IndexError, tarfile.TarError, sources.SourceError) as error:
        return {"ok": False, "problem": str(error)}
    return {"ok": bool(now - at <= limit), "at": at.isoformat(), "age_hours": round((now - at).total_seconds() / 3600, 1)}


def oldest_forecast(folder):
    made = [json.loads((Path(folder) / "forecast" / f"{region}.json").read_text())[0]["created_at"] for region in REGIONS]
    return min(made)


def trained_at(bundle):
    with tarfile.open(bundle) as opened:
        return json.load(opened.extractfile("about.json"))["trained_at"]


def last_price(api, now):
    """The start of the last published price, as the site gets it."""
    rates = sources.agile_rates(sources.agile_product(api), REFERENCE_REGION, now - pd.Timedelta("1D"), now + pd.Timedelta("2D"), api)
    return rates.index[-1]


def inputs(path, now):
    """What the last forecast was made with. Only a warning, as a forecast with less is still a forecast."""
    try:
        with closing(Archive(path)) as archive:
            run, close = archive.last_run(), archive.gas_as_of(model.GAS, now)
    except (OSError, sqlite3.Error) as error:
        return {"problem": str(error)}
    if run is None:
        return {"problem": "There has been no forecast"}
    return {"missing": run, "gas": model.GAS, "gas_age_hours": close and round((now.timestamp() - close[1]) / 3600, 1)}


def last_alerts(path, now):
    """When alerts-send last ran, and nothing of whom it told."""
    try:
        at = pd.Timestamp(int(ran_path(path).stat().st_mtime), unit="s", tz="UTC")
    except OSError:
        return {"ok": False, "at": None}
    return {"ok": bool(now - at <= ALERTS_OLD), "at": at.isoformat()}


def health(folder, bundle, archive, api=sources.OCTOPUS, now=None, alerts=None):
    now = now or pd.Timestamp.now(tz="UTC").floor("s")
    parts = {
        # Tomorrow's come out by 22:00, an hour before today's run out. So the last one is never in the past.
        "prices": _check(lambda: last_price(api, now), pd.Timedelta(0), now),
        "files": files.state(folder, int(now.timestamp())),
        "forecast": _check(lambda: oldest_forecast(folder), FORECAST_OLD, now),
        "model": _check(lambda: trained_at(bundle), MODEL_OLD, now),
        "why": _check(lambda: why.last_made(folder, now), WHY_OLD, now),
    }
    if alerts:
        parts["alerts"] = last_alerts(alerts, now)
    if not parts["model"]["ok"] and "at" in parts["model"]:
        parts["model"]["problem"] = "The training has failed since: see the journal of agile-forecast"
    report = {"ok": all(part["ok"] for part in parts.values()), "checked_at": now.isoformat(), **parts, "inputs": inputs(archive, now)}
    output.write_json(Path(folder) / "health.json", report)
    return report
