"""`health`: how old everything the server gives out is. nginx serves it at /healthz, so it says nothing of what gas costs."""

import json
import sqlite3
import tarfile
from contextlib import closing
from pathlib import Path

import pandas as pd

from . import edf, files, free_hours, model, output, sources, why
from .alerts import ran_path
from .archive import Archive
from .prices import REFERENCE_REGION, REGIONS

# Runs are at most 7 hours apart, and the site hides a forecast at 12.
FORECAST_OLD = pd.Timedelta("8h")
# It is trained at every update, so an old one means that the training fails.
MODEL_OLD = pd.Timedelta("1D")
# NESO writes these tables every day.
KEPT_OLD = pd.Timedelta("2D")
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


def last_free_hours(folder):
    """When the chances of free hours were made. A file without any is as bad as none."""
    file = json.loads((Path(folder) / "forecast" / free_hours.NAME).read_text())
    if all(day["settled"] for day in file["days"]):
        raise ValueError("The last update could give no chance of free hours for any day")
    return pd.Timestamp(file["made"], unit="s", tz="UTC")


def about(bundle):
    with tarfile.open(bundle) as opened:
        return json.load(opened.extractfile("about.json"))


def trained_at(bundle):
    return about(bundle)["trained_at"]


def years(bundle):
    """Whether half of the forecast is of the models that learn from years, and from how many days' forecasts. Only a warning, like `inputs`."""
    try:
        told = about(bundle)
    except (OSError, ValueError, KeyError, tarfile.TarError):
        # `model` says what is wrong with the bundle.
        return {}
    # A bundle of an earlier version does not say how many days there were.
    return {"years": {"in_use": bool(told.get("long_days")), "days": told.get("past_days")}}


def last_price(api, now):
    """The start of the last published price, as the site gets it."""
    rates = sources.agile_rates(sources.agile_product(api), REFERENCE_REGION, now - pd.Timedelta("1D"), now + pd.Timedelta("2D"), api)
    return rates.index[-1]


def inputs(path, now):
    """What the last forecast was made with. Only a warning, as a forecast with less is still a forecast."""
    try:
        with closing(Archive(path)) as archive:
            run, close, capacity = archive.last_run(), archive.gas_as_of(model.GAS, now), archive.last_capacity_source()
    except (OSError, sqlite3.Error) as error:
        return {"problem": str(error)}
    if run is None:
        return {"problem": "There has been no forecast"}
    # `capacity` is whose the forecast went by. Elexon's stands in for NESO's when that is old.
    return {"missing": run, "capacity": capacity, "gas": model.GAS, "gas_age_hours": close and round((now.timestamp() - close[1]) / 3600, 1)}


def kept(path, now):
    """When what run.py keeps for later tests last changed. It leaves the whole report `ok`, as no forecast uses it, but the summary tells of it."""

    def last(archive, table):
        found = archive.last_kept(table)
        if found is None:
            raise ValueError("Nothing was kept yet")
        return found

    try:
        with closing(Archive(path)) as archive:
            tables = {table: _check(lambda table=table: last(archive, table), KEPT_OLD, now) for table in sources.KEPT}
    except (OSError, sqlite3.Error) as error:
        return {"ok": False, "problem": str(error)}
    return {"ok": all(table["ok"] for table in tables.values()), **tables}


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
        "free_hours": _check(lambda: last_free_hours(folder), FORECAST_OLD, now),
        "model": _check(lambda: trained_at(bundle), MODEL_OLD, now) | years(bundle),
        "why": _check(lambda: why.last_made(folder, now), WHY_OLD, now),
    }
    if alerts:
        parts["alerts"] = last_alerts(alerts, now)
    if not parts["model"]["ok"] and "at" in parts["model"]:
        parts["model"]["problem"] = "The training has failed since: see the journal of agile-forecast"
    report = {"ok": all(part["ok"] for part in parts.values()), "checked_at": now.isoformat(), **parts, "inputs": inputs(archive, now), "kept": kept(archive, now), "edf": edf.state(folder, int(now.timestamp()))}
    output.write_json(Path(folder) / "health.json", report)
    return report
