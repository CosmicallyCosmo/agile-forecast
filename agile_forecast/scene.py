"""`scene`: the weather in each region, and how hard its power station works, for the picture behind the site's pages.

One file for all regions, `scene.json`, which the site puts into each page that
it gives out, so that the first thing drawn has the right weather:

    {"made": 1798164000, "regions": {"A": {"kind": "rain", "fall": "light", "wind": 12, "power": 0.75}, ...}}

It is only decoration. What cannot be had is left out, and the site ignores a
file that is over an hour old. The regions' pictures are in the site's
styles/scenery.css, and where they are in its app/regions.ts.
"""

import logging
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from . import sources
from .output import write_json

LONDON = ZoneInfo("Europe/London")

# Where most of a region's people are, and not the middle of it: that of South Wales is a hill 470 m up, where it rains
# far more often than in Cardiff. Against a week of what airports saw, the weather there was right 60% of the time, and
# Cardiff's 93%. So Manchester, Cardiff, Exeter, Glasgow and Inverness stand for theirs.
PLACES = {
    "A": (52.4, 0.7), "B": (52.8, -1.2), "C": (51.5, -0.1), "D": (53.2, -3.0), "E": (52.5, -2.0), "F": (54.9, -1.6), "G": (53.5, -2.2),
    "H": (51.2, -1.4), "J": (51.2, 0.4), "K": (51.5, -3.2), "L": (50.7, -3.5), "M": (53.8, -1.3), "N": (55.9, -4.3), "P": (57.5, -4.2),
}  # fmt: skip

# Sheffield Solar's numbers for the regions whose picture has solar panels.
SOLAR = {"B": 11, "C": 12, "E": 14, "H": 20, "J": 19, "K": 21, "L": 22}

# The others' generators, with their megawatts at full power.
STATIONS = {
    # Sizewell B.
    "A": {"T_SIZB-1": 605, "T_SIZB-2": 605},
    # Dinorwig and Ffestiniog, which store power by pumping water back up.
    "D": {f"T_DINO-{n}": 288 for n in range(1, 7)} | {f"T_FFES-{n}": 90 for n in range(1, 5)},
    # Hartlepool.
    "F": {"T_HRTL-1": 595, "T_HRTL-2": 595},
    # Heysham 1 and 2.
    "G": {"T_HEYM11": 530, "T_HEYM12": 530, "T_HEYM27": 620, "T_HEYM28": 620},
    # Hornsea 1 and 2, off the coast.
    "M": {f"T_HOWAO-{n}": 400 for n in range(1, 4)} | {f"T_HOWBO-{n}": 440 for n in range(1, 4)},
    # Torness.
    "N": {"T_TORN-1": 645, "T_TORN-2": 645},
    # The larger dams of the Highlands.
    "P": {
        "M_CAS-BEU01": 94, "M_CAS-CLU01": 76, "M_CAS-CON01": 95, "M_CAS-GAR01": 40, "M_CAS-KIL01": 70, "M_CAS-MOR01": 74,
        "T_GLNDO-1": 100, "T_FINL-1": 16, "M_SLOY-1": 40, "T_SLOY-2": 40, "T_SLOY-3": 40, "M_SLOY-4": 40,
    },
}  # fmt: skip


def kind_of(code):
    """From the World Meteorological Organization's codes, as Open-Meteo lists them.

    The site draws a clear sky without a cloud, so one that is mainly clear (1), with up to half of it cloud, is fair."""
    if code == 0:
        return "clear"
    if code in (1, 2, 3, 45, 48):
        return {1: "fair", 2: "fair", 3: "cloudy"}.get(code, "fog")
    if 71 <= code <= 77 or code in (85, 86):
        return "snow"
    # Thunder, with or without hail.
    return "storm" if code >= 95 else "rain"


def fall_of(code):
    """How hard rain or snow comes down, where that is little or much: the site draws it thinner or thicker.

    Drizzle and what the codes call slight is light, and what they call heavy or violent is heavy."""
    if 51 <= code <= 57 or code in (61, 66, 71, 77, 80, 85):
        return "light"
    if code in (65, 67, 75, 82, 86):
        return "heavy"
    return None


def weather():
    latitudes, longitudes = (",".join(str(place[i]) for place in PLACES.values()) for i in (0, 1))
    answer = sources.get_json(
        "https://api.open-meteo.com/v1/forecast",
        {"latitude": latitudes, "longitude": longitudes, "current": "weather_code,wind_speed_10m", "wind_speed_unit": "mph"},
        tries=2, timeout=20,
    )  # fmt: skip
    found = {}
    for region, place in zip(PLACES, answer, strict=True):
        now = place["current"]
        code = int(now["weather_code"])
        found[region] = {"kind": kind_of(code), "wind": max(0, round(now["wind_speed_10m"]))}
        if found[region]["kind"] in ("rain", "snow") and fall_of(code):
            found[region]["fall"] = fall_of(code)
    return found


def solar(region):
    """What Sheffield Solar estimates for the region, as a share of the most that its panels could make."""
    answer = sources.get_json(f"https://api.pvlive.uk/pvlive/api/v4/pes/{SOLAR[region]}", {"extra_fields": "installedcapacity_mwp"}, tries=2, timeout=20)
    [[_, _, made, most]] = answer["data"]
    return made / most


def stations(now):
    """What each station has told the grid it will do in this half hour, from Elexon: what they did comes out days later.

    From 0 to 1, and below 0 while water is being pumped back up."""
    local = datetime.fromtimestamp(now, LONDON)
    midnight = local.replace(hour=0, minute=0, second=0, microsecond=0)
    period = int(now - midnight.timestamp()) // 1800 + 1
    units = [("bmUnit", name) for station in STATIONS.values() for name in station]
    query = [("dataset", "PN"), ("settlementDate", local.date().isoformat()), ("settlementPeriod", period), *units]
    plans = sources.get_json("https://data.elexon.co.uk/bmrs/api/v1/balancing/physical/all", query, tries=2, timeout=30)["data"]
    made = {}
    for plan in plans:
        # A plan that changes within the half hour comes in parts.
        since, until = (datetime.fromisoformat(plan[key]) for key in ("timeFrom", "timeTo"))
        part = (until - since) / timedelta(minutes=30)
        made[plan["bmUnit"]] = made.get(plan["bmUnit"], 0) + (plan["levelFrom"] + plan["levelTo"]) / 2 * part
    return {
        region: sum(made.get(name, 0) for name in station) / sum(station.values())
        for region, station in STATIONS.items()
        if any(name in made for name in station)
    }


def write_scene(folder, now=None):
    now = int(now or time.time())
    regions = {region: {} for region in PLACES}

    def have(what, ask):
        try:
            return ask()
        except (sources.SourceError, KeyError, TypeError, ValueError, ZeroDivisionError) as error:
            logging.warning("without %s: %r", what, error)
            return None

    for region, found in (have("weather", weather) or {}).items():
        regions[region].update(found)
    power = have("power stations", lambda: stations(now)) or {}
    for region in SOLAR:
        share = have(f"solar in {region}", lambda region=region: solar(region))
        if share is not None:
            power[region] = share
    for region, share in power.items():
        regions[region]["power"] = round(min(max(share, -1), 1), 2)
    regions = {region: scene for region, scene in regions.items() if scene}
    if not regions:
        raise sources.SourceError("Nothing could be had for the scene")
    write_json(Path(folder) / "scene.json", {"made": now, "regions": regions})
    logging.info("wrote the scene of %d regions at %s", len(regions), datetime.fromtimestamp(now, UTC).isoformat())
