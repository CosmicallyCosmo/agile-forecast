"""Fetches the public inputs: NESO, Elexon, GOV.UK, Octopus and, for the continent, Open-Meteo and SMARD.

Every time is turned into UTC, and every half hour is known by its start.
NESO labels a half hour by its end, so half an hour is taken off there.
"""

import gzip
import http.client
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from .prices import LONDON, REFERENCE_REGION, day_ahead_from_export

HALF_HOUR = pd.Timedelta(minutes=30)
NESO = "https://api.neso.energy"
ELEXON = "https://data.elexon.co.uk/bmrs/api/v1"
OCTOPUS = "https://api.octopus.energy/v1"
EXPORT = "AGILE-OUTGOING-19-05-13"
YAHOO = "https://query2.finance.yahoo.com/v8/finance/chart/TTF=F"
NATIONAL_GAS = "https://api.nationalgas.com/operationaldata/v1/publications/gasday"
OPEN_METEO = "https://api.open-meteo.com/v1/forecast"
CARBON = "https://api.carbonintensity.org.uk"
ODRE = "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets"
# The Bundesnetzagentur's figures of the German market. 4359 is the residual load: demand less wind and sun.
SMARD = "https://www.smard.de/app/chart_data/4359/DE"
BANK_HOLIDAYS = "https://www.gov.uk/bank-holidays.json"

EMBEDDED = "db6c038f-98af-4570-ab60-24d71ebd0ae5"
FAR_DEMAND = "7c0411cd-2714-4bb5-a408-adb065edf34d"
WIND_14_DAYS = "93c3048e-1dab-4057-a2a9-417540583929"
WIND_DAY_AHEAD = "b2f03146-f05d-4824-a663-3a4f36090c71"
FUELS = ("NUCLEAR", "CCGT", "OCGT")
# Of the last weeks, as first published, and of all years before, revised since.
FRANCE_NOW = "eco2mix-national-tr"
FRANCE_BEFORE = "eco2mix-national-cons-def"
AUCTION = "4f27eea5-7038-4f73-9740-e3e4ad47c26a"
OPMR = "0eede912-8820-4c66-a58a-f7436d36b95f"


class SourceError(Exception):
    """A source could not be reached, or sent something unexpected."""

    status = None


def get(url, params=None, tries=3, timeout=60, body=None):
    """`body`, if there is one, is posted as JSON."""
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(url, headers={"User-Agent": "agile-forecast", "Accept-Encoding": "gzip"})
    if body is not None:
        request.data = json.dumps(body).encode()
        request.add_header("Content-Type", "application/json")
    status = None
    for attempt in range(1, tries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read()
                return gzip.decompress(body) if response.headers.get("Content-Encoding") == "gzip" else body
        except urllib.error.HTTPError as error:
            status = error.code
            problem = f"{error.code} {error.read()[:200]!r}"
            if error.code < 500 and error.code != 429:
                break
        except (OSError, http.client.HTTPException, EOFError, zlib.error) as error:
            problem = repr(error)
        if attempt < tries:
            time.sleep(5 * attempt)
    failure = SourceError(f"{url.split('?')[0]}: {problem}")
    failure.status = status
    raise failure


def get_json(url, params=None, **options):
    try:
        return json.loads(get(url, params, **options))
    except ValueError as error:
        raise SourceError(f"{url} did not send JSON") from error


def neso_table(resource, limit=32000, **options):
    """All rows of a NESO table."""
    result = get_json(f"{NESO}/api/3/action/datastore_search", {"resource_id": resource, "limit": limit}, **options)["result"]
    if result["total"] > len(result["records"]):
        raise SourceError(f"{resource} has {result['total']} rows, more than expected")
    return pd.DataFrame(result["records"])


def neso_changed(resource, **options):
    """When NESO last wrote a table. NaT if it doesn't say."""
    return pd.Timestamp(get_json(f"{NESO}/api/3/action/resource_show", {"id": resource}, **options)["result"].get("last_modified"), tz="UTC")


def neso_sql(sql):
    return pd.DataFrame(get_json(f"{NESO}/api/3/action/datastore_search_sql", {"sql": sql})["result"]["records"])


def bank_holidays():
    events = get_json(BANK_HOLIDAYS)["england-and-wales"]["events"]
    return sorted(event["date"] for event in events)


# ------------------------------------------------------------ embedded wind and solar


def parse_embedded(rows):
    """DATE_GMT and TIME_GMT are the end of each half hour, in UTC."""
    day = pd.to_datetime(rows["DATE_GMT"].astype(str).str[:10], utc=True)
    ends = day + pd.to_timedelta(rows["TIME_GMT"].astype(str).str[:5] + ":00")
    frame = pd.DataFrame(
        {
            "solar": pd.to_numeric(rows["EMBEDDED_SOLAR_FORECAST"], errors="coerce").to_numpy(),
            "wind": pd.to_numeric(rows["EMBEDDED_WIND_FORECAST"], errors="coerce").to_numpy(),
        },
        index=pd.DatetimeIndex(ends - HALF_HOUR, name="start"),
    ).dropna()
    return frame[~frame.index.duplicated()].sort_index()


def embedded_now():
    return parse_embedded(neso_table(EMBEDDED))


# ------------------------------------------------------------ demand


def parse_near_demand(rows):
    """Elexon's NDF: until the end of tomorrow. Indexed by when each release came out and the half hour it is for."""
    return pd.DataFrame(
        {
            "published": pd.to_datetime(rows["publishTime"], utc=True),
            "start": pd.to_datetime(rows["startTime"], utc=True),
            "demand": pd.to_numeric(rows["demand"]),
        }
    )


def near_demand(day):
    """Every release of a day in UTC, in the order that Elexon sends them. That matters: see `pick_near_demand`."""
    data = get_json(f"{ELEXON}/datasets/NDF", {"publishDateTimeFrom": f"{day:%Y-%m-%d}", "publishDateTimeTo": f"{day + pd.Timedelta('1D'):%Y-%m-%d}"})["data"]
    if not data:
        raise SourceError("Elexon has no demand forecast for that time")
    return parse_near_demand(pd.DataFrame(data))


def _clock(text):
    """The label 1730, on London's clock, as minutes after midnight. It is the end of a half hour."""
    value = int(text)
    return value // 100 * 60 + value % 100


def far_demand_from_points(points):
    """Half-hourly demand, 2 to 14 days ahead, from the points NESO publishes of each day.

    NESO keeps old forecasts only as these points: values at set times, and the
    highest or lowest within a range, which are put in its middle. A curve that
    never overshoots joins them. It is about 400 MW off the half-hourly forecast.
    """
    knots = {}
    for row in points.itertuples():
        begin, end = _clock(row.CP_ST_TIME), _clock(row.CP_END_TIME)
        minutes = (begin + end) / 2 if end >= begin else begin
        day = pd.Timestamp(str(row.TARGETDATE)[:10])
        moment = (day + pd.Timedelta(minutes=minutes)).tz_localize(LONDON, ambiguous=False, nonexistent="shift_forward")
        knots[(moment - HALF_HOUR).tz_convert("UTC")] = float(row.FORECASTDEMAND)
    times = pd.DatetimeIndex(sorted(knots))
    starts = pd.date_range(times[0].ceil("30min"), times[-1].floor("30min"), freq="30min", name="start")
    hours = lambda index: (index - times[0]).total_seconds().to_numpy() / 3600
    curve = PchipInterpolator(hours(times), [knots[moment] for moment in times])
    return pd.DataFrame({"demand": curve(hours(starts))}, index=starts)


def parse_far_demand(rows):
    ends = pd.to_datetime(rows["GDATETIME"], utc=True)
    index = pd.DatetimeIndex(ends - HALF_HOUR, name="start")
    return pd.DataFrame({"demand": pd.to_numeric(rows["NATIONALDEMAND"], errors="coerce").to_numpy()}, index=index).dropna().sort_index()


def far_demand_now():
    return parse_far_demand(neso_table(FAR_DEMAND))


# ------------------------------------------------------------ power stations


def parse_capacity(rows):
    """What could be generated or imported at the day's peak, beyond the reserve, by the day it was published and the day it is for.

    `level` is the part of it that Elexon's figures lack: see `elexon_capacity`. NESO's answer has no columns when it has no rows.
    """
    if rows.empty:
        return pd.DataFrame(columns=["published", "day", "capacity", "level"])
    rows = rows.rename(columns=lambda name: re.sub(r"\s+", " ", name.replace("I/C", "IC")).strip())
    number = lambda name: pd.to_numeric(rows[name], errors="coerce")
    level = number("Maximum IC Import") - number("Constrained Plant").fillna(0)
    return pd.DataFrame(
        {
            "published": rows["Publish Date"].astype(str).str[:10],
            "day": rows["Date"].astype(str).str[:10],
            "capacity": number("Generator Availability") - number("OPMR total") + level,
            "level": level,
        }
    ).dropna()


def capacity_since(day):
    return parse_capacity(neso_sql(f"SELECT * FROM \"{OPMR}\" WHERE \"Publish Date\" >= '{pd.Timestamp(day):%Y-%m-%d}'"))


def capacity_latest(issues=30):
    """The newest issues, however old they are. There is one a day, of 13 or 14 days."""
    return parse_capacity(neso_sql(f'SELECT * FROM "{OPMR}" ORDER BY "Publish Date" DESC LIMIT {14 * issues}'))


def parse_elexon_capacity(surplus, demand, now):
    """NESO's figure less its `level`, by day.

    NESO's surplus is what is available less the reserve and the peak demand, so the surplus and the peak demand together
    are what is available less the reserve. Elexon has both, but not what the cables can bring nor the plant that the
    grid can't take power from.
    """
    parts = []
    for rows, column in ((surplus, "surplus"), (demand, "nationalDemand")):
        # The surplus comes out every hour and the demand at 14:45.
        rows = rows[pd.to_datetime(rows["publishTime"], utc=True) > now - pd.Timedelta("2D")]
        parts.append(pd.Series(pd.to_numeric(rows[column], errors="coerce").to_numpy(), index=rows["forecastDate"].astype(str).str[:10].to_numpy(), dtype=float))
    both = (parts[0] + parts[1]).dropna()
    if both.empty:
        raise SourceError("Elexon has no recent surplus and peak demand")
    return both


def elexon_capacity(now):
    return parse_elexon_capacity(*(pd.DataFrame(_elexon(f"forecast/{name}/daily", {})) for name in ("surplus", "demand")), now)


def _by_day(rows, names, figures):
    """What a table of NESO's says of each name and day, in megawatts."""
    days = pd.to_datetime(rows["Date"]).dt.strftime("%Y-%m-%d")
    table = pd.DataFrame({"name": rows[names].astype(str), "day": days, "mw": pd.to_numeric(rows[figures], errors="coerce")}).dropna()
    if table.empty:
        raise SourceError("the table has no figures")
    return {(row.name, row.day): float(row.mw) for row in table.itertuples(index=False)}


def parse_downward_margin(rows):
    """How far the least demand of each day, 2 to 14 days ahead, is above what can't be turned down. `1B` is overnight and `3B` in the afternoon.

    NESO's name of it is the negative reserve active power margin. Its column is named after the area.
    """
    [figures] = [name for name in rows if name.startswith("MW away from risk")]
    return _by_day(rows, "CP", figures)


def parse_wind_farms(rows):
    """What each wind farm could give in enough wind, by day, 2 to 14 days ahead."""
    return _by_day(rows, "BMU_ID", "MW")


# What NESO publishes of the days to come and keeps no old copies of. No model uses it yet: run.py keeps it, so that it can be tested one day.
KEPT = {
    "downward_margin": ("4c391daa-14e2-4991-a476-5539033ebb3d", parse_downward_margin),
    "downward_margin_scotland": ("c2861f81-b400-4456-870e-d51a4b530331", parse_downward_margin),
    "wind_farms": ("7aa508eb-36f5-4298-820f-2fa6745ae2e7", parse_wind_farms),
}


def parse_availability(rows):
    """Elexon's outlook for a fuel, by day, 2 to 14 days ahead."""
    return pd.DataFrame(
        {
            "published": pd.to_datetime(rows["publishTime"], utc=True),
            "day": rows["forecastDate"].astype(str).str[:10],
            "mw": pd.to_numeric(rows["outputUsable"], errors="coerce"),
        }
    ).dropna()


def availability_now(fuel):
    return parse_availability(pd.DataFrame(_elexon("forecast/availability/daily", {"fuelType": fuel})))


def availability_history(since, until):
    """The releases between two times, for every fuel. There is one an hour."""
    rows = pd.DataFrame(_elexon("datasets/FOU2T14D", {"publishDateTimeFrom": _stamp(since), "publishDateTimeTo": _stamp(until)}))
    return parse_availability(rows).assign(fuel=rows["fuelType"])


def _elexon(path, params):
    data = get_json(f"{ELEXON}/{path}", params | {"format": "json"}).get("data")
    if not data:
        raise SourceError(f"Elexon has no {path} for {params}")
    return data


def _stamp(moment):
    return pd.Timestamp(moment).tz_convert("UTC").strftime("%Y-%m-%dT%H:%MZ")


def wind(since, until):
    """Releases of the forecast for metered wind farms, up to 3 days ahead. Hourly, so the half hours between are drawn in."""
    rows = pd.DataFrame(_elexon("datasets/WINDFOR", {"publishDateTimeFrom": _stamp(since), "publishDateTimeTo": _stamp(until)}))
    releases = {}
    for published, release in rows.groupby("publishTime"):
        hourly = pd.Series(pd.to_numeric(release["generation"]).to_numpy(), index=pd.DatetimeIndex(pd.to_datetime(release["startTime"], utc=True)))
        releases[pd.Timestamp(published)] = half_hourly(hourly[~hourly.index.duplicated()].sort_index().to_frame("bm_wind"))
    return releases


def margin(since, until):
    """Releases of the margin the system operator expects, until 03:30 a day or two ahead."""
    rows = pd.DataFrame(_elexon("datasets/MELNGC", {"publishDateTimeFrom": _stamp(since), "publishDateTimeTo": _stamp(until), "boundary": "N"}))
    rows = rows[rows["boundary"] == "N"]
    releases = {}
    for published, release in rows.groupby("publishTime"):
        index = pd.DatetimeIndex(pd.to_datetime(release["startTime"], utc=True), name="start")
        releases[pd.Timestamp(published)] = pd.DataFrame({"margin": pd.to_numeric(release["margin"]).to_numpy()}, index=index)
    return releases


def half_hourly(hourly):
    frame = hourly.resample("30min").interpolate(method="time", limit=1, limit_area="inside")
    frame.index.name = "start"
    return frame


def neso_wind(resource, time_column, value_column):
    rows = neso_table(resource)
    index = pd.DatetimeIndex(pd.to_datetime(rows[time_column], utc=True), name="start")
    return pd.DataFrame({"bm_wind": pd.to_numeric(rows[value_column], errors="coerce").to_numpy()}, index=index)


def wind_14_days_now():
    return neso_wind(WIND_14_DAYS, "Datetime", "Wind_Forecast")


def wind_day_ahead_now():
    return neso_wind(WIND_DAY_AHEAD, "Datetime_GMT", "Incentive_forecast")


# ------------------------------------------------------------ French reactors


def french_nuclear(since, until, dataset=FRANCE_NOW):
    """What French reactors made, in MW, from RTE by way of ODRE. The rows of times to come are empty."""
    where = f"nucleaire is not null and date_heure >= '{_stamp(since)}' and date_heure < '{_stamp(until)}'"
    rows = get_json(f"{ODRE}/{dataset}/exports/json", {"select": "date_heure,nucleaire", "where": where}, timeout=120)
    if not rows:
        raise SourceError("RTE has no nuclear output for that time")
    index = pd.DatetimeIndex(pd.to_datetime([row["date_heure"] for row in rows], utc=True), name="start")
    mw = pd.Series([float(row["nucleaire"]) for row in rows], index=index)
    return mw[~mw.index.duplicated()].sort_index()


# ------------------------------------------------------------ weather

# The places and quantities AgilePredict uses. The wind belt is where the wind farms are that Britain's cables lead to.
FRANCE = {"latitude": 47.0, "longitude": 2.0}
BRITAIN = {"latitude": 54.0, "longitude": 2.3}
WIND_BELT = [(53.6, 9.3), (54.6, 9.2), (54.4, 6.6), (52.9, 5.6), (56.0, 8.6), (51.5, 2.8), (50.2, 2.8)]
# What Germany's residual load is forecast from, each the mean of a quantity over places, north and east: the wind where
# its turbines stand at sea and on land, the sun where its panels are and the warmth where its people are. Some are in
# the Low Countries and Denmark, which have the same weather and trade with it freely.
CONTINENT = {
    "de_sea_cf": ("wind_speed_100m", [(53.0, 8.0), (54.4, 9.2), (54.4, 6.6), (54.6, 13.2), (52.9, 4.0), (51.6, 2.9), (56.0, 8.6)]),
    "de_land_cf": ("wind_speed_100m", [(52.3, 12.5), (51.3, 10.0), (52.2, 5.3)]),
    "de_rad": ("shortwave_radiation", [(52.3, 12.5), (51.3, 10.0), (51.4, 7.2), (48.9, 9.0), (48.4, 11.7), (52.2, 5.3), (50.8, 4.4)]),
    "de_temp": ("temperature_2m", [(52.3, 12.5), (51.4, 7.2), (48.9, 9.0), (48.4, 11.7), (53.55, 10.0), (50.1, 8.7), (52.2, 5.3), (50.8, 4.4)]),
}


def wind_capacity_factor(speed):
    """Roughly what share of its power a turbine makes, from the wind in m/s."""
    speed = np.asarray(speed, dtype=float)
    return np.where(speed >= 25, 0.0, np.clip((speed**3 - 27) / (12**3 - 27), 0, 1))


def _open_meteo(url, quantities, suffixes, params):
    """For each suffix, a table for each place with a column for each quantity."""
    asked = {"hourly": ",".join(name + suffix for suffix in suffixes for name in quantities), "wind_speed_unit": "ms", "timeformat": "unixtime", "timezone": "UTC"}
    answer = get_json(url, asked | params)
    places = answer if isinstance(answer, list) else [answer]
    try:
        index = pd.DatetimeIndex(pd.to_datetime(places[0]["hourly"]["time"], unit="s", utc=True), name="start")
        return [
            [pd.DataFrame({name: place["hourly"][name + suffix] for name in quantities}, index=index, dtype=float) for place in places]
            for suffix in suffixes
        ]
    except (LookupError, TypeError, ValueError) as error:
        raise SourceError("Open-Meteo sent an unexpected shape") from error


def _many(places):
    """Several places in one request. Open-Meteo answers in the order asked."""
    # One model for the whole week: the default changes from one to another part of the way.
    return {"latitude": ",".join(str(north) for north, _ in places), "longitude": ",".join(str(east) for _, east in places), "models": "ecmwf_ifs025"}


def weather(params, url=OPEN_METEO, suffixes=("",)):
    """Half-hourly weather for each suffix, from three requests. `params` says which days."""
    france = _open_meteo(url, ["wind_speed_10m", "shortwave_radiation"], suffixes, FRANCE | params)
    britain = _open_meteo(url, ["temperature_2m", "wind_speed_10m", "direct_radiation"], suffixes, BRITAIN | params)
    belt = _open_meteo(url, ["wind_speed_100m"], suffixes, _many(WIND_BELT) | params)
    return [_join_weather(*places) for places in zip(france, britain, belt)]


def _mean_capacity_factor(speeds):
    """The mean of what a turbine makes at each place, a column of `speeds`. Empty where a place has a gap."""
    return pd.DataFrame(wind_capacity_factor(speeds), index=speeds.index).where(speeds.notna().to_numpy()).mean(axis=1, skipna=False)


def _join_weather(france, britain, belt):
    [france], [britain] = france, britain
    factors = _mean_capacity_factor(pd.concat([place["wind_speed_100m"] for place in belt], axis=1))
    hourly = pd.concat(
        [
            france.rename(columns={"wind_speed_10m": "fr_wind", "shortwave_radiation": "fr_rad"}),
            britain.rename(columns={"temperature_2m": "temp_2m", "wind_speed_10m": "wind_10m", "direct_radiation": "rad"}),
            factors.rename("eu_wind_cf"),
        ],
        axis=1,
    )
    return half_hourly(hourly)


def weather_now():
    return weather({"forecast_days": 16})[0]


def continental_weather(params, url=OPEN_METEO, suffixes=("",)):
    """The columns of CONTINENT by half hour for each suffix, from one request for all of its places."""
    places = list(dict.fromkeys(place for _, among in CONTINENT.values() for place in among))
    quantities = list(dict.fromkeys(quantity for quantity, _ in CONTINENT.values()))
    answers = _open_meteo(url, quantities, suffixes, _many(places) | params)
    if len(answers[0]) != len(places):
        raise SourceError("Open-Meteo sent an unexpected shape: not as many places as were asked for")
    return [_continental_means(dict(zip(places, tables))) for tables in answers]


def _continental_means(by_place):
    """A mean over fewer places would be another quantity, so an hour for which a place has a gap is left empty."""
    means = {}
    for name, (quantity, places) in CONTINENT.items():
        values = pd.concat([by_place[place][quantity] for place in places], axis=1)
        means[name] = _mean_capacity_factor(values) if quantity == "wind_speed_100m" else values.mean(axis=1, skipna=False)
    return half_hourly(pd.DataFrame(means))


def continental_weather_now():
    return continental_weather({"forecast_days": 16})[0]


# What residual.py learns the residual load of Germany, France and Britain from: wind where the turbines stand, sun where the
# panels are, warmth where people live. The Low Countries and Denmark count with Germany, as in CONTINENT.
PLACES = {
    "de_nw": (53.0, 8.0, "wind"),
    "de_sh": (54.4, 9.2, "wind"),
    "de_bight": (54.4, 6.6, "wind"),
    "de_baltic": (54.6, 13.2, "wind"),
    "de_east": (52.3, 12.5, "wind sun temp"),
    "de_mid": (51.3, 10.0, "wind sun"),
    "de_ruhr": (51.4, 7.2, "temp sun"),
    "de_sw": (48.9, 9.0, "sun temp"),
    "de_bav": (48.4, 11.7, "sun temp"),
    "de_ham": (53.55, 10.0, "temp"),
    "de_fra": (50.1, 8.7, "temp"),
    "de_nl": (52.2, 5.3, "wind sun temp"),
    "de_nl_sea": (52.9, 4.0, "wind"),
    "de_be": (50.8, 4.4, "sun temp"),
    "de_be_sea": (51.6, 2.9, "wind"),
    "de_dk_w": (56.0, 8.6, "wind"),
    "fr_paris": (48.85, 2.35, "temp"),
    "fr_lyon": (45.76, 4.84, "temp"),
    "fr_west": (47.3, -1.5, "temp wind"),
    "fr_north": (49.8, 2.8, "wind"),
    "fr_south": (43.9, 2.0, "sun temp wind"),
    "gb_dogger": (54.9, 1.9, "wind"),
    "gb_hornsea": (53.9, 1.8, "wind"),
    "gb_anglia": (52.2, 2.5, "wind"),
    "gb_thames": (51.6, 1.5, "wind"),
    "gb_moray": (58.2, -2.8, "wind"),
    "gb_forth": (56.3, -2.2, "wind"),
    "gb_irish": (53.8, -3.6, "wind"),
    "gb_borders": (55.5, -3.8, "wind"),
    "gb_highland": (57.3, -4.5, "wind"),
    "gb_wales": (52.4, -3.6, "wind"),
    "gb_south": (51.3, -1.0, "sun temp"),
    "gb_mid": (52.6, -1.5, "sun temp"),
    "gb_sw": (50.8, -3.5, "sun"),
    "gb_east": (52.5, 0.5, "sun wind"),
    "gb_london": (51.5, -0.1, "temp"),
    "gb_manc": (53.5, -2.2, "temp sun"),
    "gb_glasgow": (55.9, -4.2, "temp"),
}
PLACE_QUANTITIES = {"wind": "wind_speed_100m", "sun": "shortwave_radiation", "temp": "temperature_2m"}
PLACE_COLUMNS = [f"{name}_{quantity}" for name, (_, _, quantities) in PLACES.items() for quantity in quantities.split()]
# Europe's, America's and Germany's. Their mean is nearer to what happens than any of them. ICON's ends after 7 days.
WEATHER_MODELS = ("ecmwf_ifs025", "gfs_global", "icon_global")


def place_weather(params, url=OPEN_METEO, suffixes=("",)):
    """PLACE_COLUMNS by half hour for each suffix, from one request. Each is the mean of those of WEATHER_MODELS that have a figure.

    Wind is the share of its power that a turbine makes, as a mean of wind speeds would hide one model's calm in another's storm.
    """
    where = {"latitude": ",".join(str(north) for north, _, _ in PLACES.values()), "longitude": ",".join(str(east) for _, east, _ in PLACES.values())}

    def ask(models):
        # With one model the names in the answer have no model in them.
        endings = [f"_{name}" for name in models] if len(models) > 1 else [""]
        asked = {"hourly": ",".join(name + suffix for suffix in suffixes for name in PLACE_QUANTITIES.values()), "models": ",".join(models)}
        answer = get_json(url, asked | where | {"wind_speed_unit": "ms", "timeformat": "unixtime", "timezone": "UTC"} | params)
        try:
            if len(answer) != len(PLACES):
                raise SourceError("Open-Meteo sent an unexpected shape: not as many places as were asked for")
            return [[_by_place(answer, suffix + ending) for ending in endings] for suffix in suffixes]
        except (LookupError, TypeError, ValueError) as error:
            raise SourceError("Open-Meteo sent an unexpected shape") from error

    try:
        tables = ask(WEATHER_MODELS)
    except SourceError as error:
        # It refuses the whole request if it has no such model any more.
        if error.status != 400:
            raise
        answers = []
        for name in WEATHER_MODELS:
            try:
                answers.append(ask([name]))
            except SourceError as alone:
                if alone.status != 400:
                    raise
        if not answers:
            raise
        tables = [[table for answer in answers for table in answer[position]] for position in range(len(suffixes))]
    means = [pd.concat(models).groupby(level=0).mean() for models in tables]
    if means[0].isna().all(axis=None):
        raise SourceError("Open-Meteo has no weather from any of the models")
    return means


def _by_place(answer, ending):
    """What one weather model said, from the figures whose names end with its own. Empty where it says nothing."""
    index = pd.DatetimeIndex(pd.to_datetime(answer[0]["hourly"]["time"], unit="s", utc=True), name="start")
    columns = {}
    for (name, (_, _, quantities)), place in zip(PLACES.items(), answer):
        for quantity in quantities.split():
            columns[f"{name}_{quantity}"] = place["hourly"].get(PLACE_QUANTITIES[quantity] + ending, float("nan"))
    frame = half_hourly(pd.DataFrame(columns, index=index, dtype=float))
    for name in frame:
        if name.endswith("_wind"):
            frame[name] = np.where(frame[name].isna(), float("nan"), wind_capacity_factor(frame[name]))
    return frame


def place_weather_now():
    """Of the last 3 days too, as the newest runs have them. A run learns from those, so days without a run leave no gap."""
    return place_weather({"past_days": 3, "forecast_days": 16})[0]


# ------------------------------------------------------------ Germany, and its neighbours' residual load


def parse_smard(answer):
    """A week of SMARD's, by the hour. A figure is the MWh of that hour, which is its mean in MW. Hours not out yet are empty."""
    try:
        rows = [(stamp, value) for stamp, value in answer["series"] if value is not None]
        index = pd.DatetimeIndex(pd.to_datetime([stamp for stamp, _ in rows], unit="ms", utc=True), name="start")
        return pd.Series([value for _, value in rows], index=index, dtype=float)
    except (LookupError, TypeError, ValueError) as error:
        raise SourceError("SMARD sent a week in an unexpected shape") from error


def smard_weeks(since):
    """The names of SMARD's files from the week that `since` is in: each is the week's first moment, in milliseconds."""
    try:
        stamps = sorted(int(stamp) for stamp in get_json(f"{SMARD}/index_hour.json")["timestamps"])
    except (LookupError, TypeError, ValueError) as error:
        raise SourceError("SMARD sent its list of weeks in an unexpected shape") from error
    first = max((stamp for stamp in stamps if stamp <= since.timestamp() * 1000), default=0)
    return [stamp for stamp in stamps if stamp >= first]


def german_residual_load(since, pause=0):
    """Germany's demand less its wind and sun, as it was from `since` on, in MW by the hour. From SMARD, a request for each week after one for the list of them."""
    weeks = [pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC", name="start"))]
    for stamp in smard_weeks(since):
        weeks.append(parse_smard(get_json(f"{SMARD}/4359_DE_hour_{stamp}.json")))
        time.sleep(pause)
    load = pd.concat(weeks)
    load = load[~load.index.duplicated() & (load.index >= since)].sort_index()
    if not len(load):
        raise SourceError("SMARD has no residual load for that time")
    return load


def french_residual_load(since, until, dataset=FRANCE_NOW):
    """What France used less what its wind and sun made, in MW by the half hour, from RTE by way of ODRE."""
    where = f"consommation is not null and eolien is not null and solaire is not null and date_heure >= '{_stamp(since)}' and date_heure < '{_stamp(until)}'"
    rows = get_json(f"{ODRE}/{dataset}/exports/json", {"select": "date_heure,consommation,eolien,solaire", "where": where}, timeout=120)
    if not rows:
        raise SourceError("RTE has no demand for that time")
    index = pd.DatetimeIndex(pd.to_datetime([row["date_heure"] for row in rows], utc=True), name="start")
    mw = pd.Series([float(row["consommation"]) - float(row["eolien"]) - float(row["solaire"]) for row in rows], index=index)
    # It has quarters of an hour too, of late.
    return mw[~mw.index.duplicated() & (mw.index.minute % 30 == 0)].sort_index()


def british_residual_load(since, until):
    """What Britain used less what its metered wind farms made, in MW by the half hour, from Elexon. 28 days at most."""
    days = {"settlementDateFrom": f"{pd.Timestamp(since).tz_convert(LONDON):%Y-%m-%d}", "settlementDateTo": f"{pd.Timestamp(until).tz_convert(LONDON):%Y-%m-%d}"}
    by_start = lambda rows, column: pd.Series([float(row[column]) for row in rows], index=pd.to_datetime([row["startTime"] for row in rows], utc=True)).groupby(level=0).last()
    demand = by_start(_elexon("demand/outturn", days), "initialDemandOutturn")
    wind = by_start(get_json(f"{ELEXON}/datasets/FUELHH/stream", [*days.items(), ("fuelType", "WIND")]), "generation")
    mw = (demand - wind).dropna().rename_axis("start")
    mw = mw[(mw.index >= since) & (mw.index < until)]
    if not len(mw):
        raise SourceError("Elexon has no demand and wind for that time")
    return mw


# ------------------------------------------------------------ gas


def parse_yahoo(answer):
    """Dutch gas, in EUR/MWh: the close of each day of trade by the time that it began in New York, and the latest price of today by its own."""
    try:
        [result] = answer["chart"]["result"]
        prices = pd.Series(result["indicators"]["quote"][0]["close"], index=pd.to_datetime(result["timestamp"], unit="s", utc=True), dtype=float)
    except (LookupError, TypeError, ValueError) as error:
        raise SourceError("Yahoo sent gas prices in an unexpected shape") from error
    prices = prices[prices > 0].sort_index()
    if not len(prices):
        raise SourceError("Yahoo has no gas prices for that time")
    return prices


def yahoo(since, now):
    """From the same place as AgilePredict. For the model only: these prices are not ours to pass on.

    Asked once. If Yahoo refuses, that is its answer.
    """
    period = {"period1": int(since.timestamp()), "period2": int((now + pd.Timedelta("1D")).timestamp())}
    return parse_yahoo(get_json(YAHOO, {**period, "interval": "1d"}, tries=1, timeout=20))


def yahoo_closes(prices):
    """The past by when each became the latest: a day's close once that day is over in New York."""
    days = prices.index.tz_convert("America/New_York").normalize()
    closes = pd.DataFrame({"day": days.strftime("%Y-%m-%d"), "known": (days + pd.DateOffset(days=1)).tz_convert("UTC"), "price": prices.to_numpy()})
    return closes.drop_duplicates("day", keep="last")


# A gas day's price has been seen to come out at 11:40 UTC the day after, weekends included.
NATIONAL_GAS_OUT = pd.Timedelta(hours=35, minutes=40)


def parse_national_gas(answer):
    """The average price of a day's trades in British gas, in p/kWh, by the gas day, and when it was published."""
    try:
        [found] = answer
        rows = found["publications"]
        frame = pd.DataFrame(
            {
                "day": [row["applicableFor"][:10] for row in rows],
                "known": pd.to_datetime([row["generatedTimeStamp"] for row in rows], utc=True),
                "price": pd.to_numeric([row["value"] for row in rows]),
            }
        )
    except (LookupError, TypeError, ValueError) as error:
        raise SourceError("National Gas sent prices in an unexpected shape") from error
    return frame[frame["price"] > 0].sort_values("day").drop_duplicates("day", keep="last")


def national_gas(first, last):
    """The system average price of each gas day between two, as far as they are out. Asked once."""
    days = {"fromDate": f"{first:%Y-%m-%d}", "toDate": f"{last:%Y-%m-%d}"}
    return parse_national_gas(get_json(NATIONAL_GAS, body={**days, "publicationIds": ["PUBOB603"], "latestValue": "Y"}, tries=1, timeout=20))


# The mean of a day's trades by each hour has been seen to come out at 08:45 UTC the day after, three hours before the price of the day.
GAS_SO_FAR_OUT = pd.Timedelta(hours=32, minutes=45)
# About one of these in 140 has lost its first digit, or has a wrong one, and on 4 days of 740 that was the last. No true
# one was further than 9% from the middle one of its day.
GAS_SO_FAR_NEAR = 0.15
# No day had fewer than 9. With one or two, a wrong one can't be told.
GAS_SO_FAR_LEAST = 3


def parse_national_gas_so_far(answer, day):
    """The last of a day's means by the hour, in p/kWh, that is near the middle one. Its price for the day is mostly within 1% of it."""
    try:
        [found] = answer
        rows = sorted((row["applicableAt"], float(row["value"])) for row in found["publications"] if row["applicableFor"][:10] == day)
    except (LookupError, TypeError, ValueError) as error:
        raise SourceError("National Gas sent prices by the hour in an unexpected shape") from error
    prices = pd.Series([price for _, price in rows if price > 0], dtype=float)
    near = prices[(prices / prices.median() - 1).abs() <= GAS_SO_FAR_NEAR]
    if len(rows) < GAS_SO_FAR_LEAST or not len(near):
        raise SourceError(f"National Gas has no price by the hour to go by for {day}")
    return float(near.iloc[-1])


def national_gas_so_far(day):
    """What yesterday's gas cost, before its price of the day is out. Asked once."""
    day = f"{day:%Y-%m-%d}"
    body = {"fromDate": day, "toDate": day, "publicationIds": ["PUBOB47"], "latestValue": "N"}
    return parse_national_gas_so_far(get_json(NATIONAL_GAS, body=body, tries=1, timeout=20), day)


# ------------------------------------------------------------ the grid

INTERCONNECTORS = ("INTFR", "INTIFA2", "INTELEC", "INTNED", "INTNEM", "INTVKL", "INTNSL", "INTIRL", "INTEW", "INTGRNL")


def _carbon_intensity(path, since, until):
    """From NESO's Carbon Intensity API: the half hours between two times, 14 days at most. Those to come are its forecast."""
    # It takes a time for the end of a half hour, and gives the one that ends then too.
    return get_json(f"{CARBON}/{path}/{_stamp(pd.Timestamp(since) + HALF_HOUR)}/{_stamp(until)}")["data"]


def grid_mix(since, until):
    """The share of each source in Britain's electricity, in percent."""
    rows = _carbon_intensity("generation", since, until)
    index = pd.DatetimeIndex(pd.to_datetime([row["from"] for row in rows], utc=True), name="start")
    return pd.DataFrame([{part["fuel"]: float(part["perc"]) for part in row["generationmix"]} for row in rows], index=index)


def grid_carbon(since, until):
    """The `grams` of CO2 for each kWh, measured where that is out, and the `band` that NESO puts it in."""
    rows = [(row["from"], row["intensity"]) for row in _carbon_intensity("intensity", since, until)]
    index = pd.DatetimeIndex(pd.to_datetime([start for start, _ in rows], utc=True), name="start")
    grams = [said["forecast"] if said["actual"] is None else said["actual"] for _, said in rows]
    return pd.DataFrame({"grams": pd.to_numeric(pd.Series(grams, dtype=object)).to_numpy(dtype=float), "band": [said["index"] for _, said in rows]}, index=index).dropna()


def cables(since, until):
    """What came in on each cable from abroad, in MW, by half hour. Below 0 went out."""
    query = [("settlementDateFrom", f"{pd.Timestamp(since).tz_convert(LONDON):%Y-%m-%d}"), ("settlementDateTo", f"{pd.Timestamp(until).tz_convert(LONDON):%Y-%m-%d}")]
    rows = pd.DataFrame(get_json(f"{ELEXON}/datasets/FUELHH", [*query, *(("fuelType", name) for name in INTERCONNECTORS)])["data"], columns=["startTime", "publishTime", "fuelType", "generation"])
    rows["start"] = pd.to_datetime(rows["startTime"], utc=True)
    # A figure that was corrected comes twice.
    rows = rows.sort_values("publishTime").drop_duplicates(["start", "fuelType"], keep="last")
    return rows.pivot(index="start", columns="fuelType", values="generation").astype(float)


# ------------------------------------------------------------ prices


def agile_product(api=OCTOPUS):
    """The Agile tariff on sale. `api` can be a server that passes on what Octopus says."""
    products = get_json(f"{api}/products/", {"page_size": 100})["results"]
    codes = [product["code"] for product in products if product["code"].startswith("AGILE-") and product["direction"] == "IMPORT"]
    if not codes:
        raise SourceError("No Agile tariff is on sale")
    return max(codes)


def agile_rates(product, region, since, until, api=OCTOPUS):
    """Published prices, with and without VAT."""
    stamp = lambda moment: pd.Timestamp(moment).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    url = f"{api}/products/{product}/electricity-tariffs/E-1R-{product}-{region}/standard-unit-rates/"
    rows, page = [], 1
    while True:
        answer = get_json(url, {"period_from": stamp(since), "period_to": stamp(until), "page_size": 1500, "page": page})
        rows += answer["results"]
        if not answer["next"]:
            break
        page += 1
    frame = pd.DataFrame(rows, columns=["valid_from", "value_exc_vat", "value_inc_vat"])
    index = pd.DatetimeIndex(pd.to_datetime(frame["valid_from"], utc=True), name="start")
    frame = frame.set_index(index)[["value_exc_vat", "value_inc_vat"]]
    return frame[~frame.index.duplicated()].sort_index()


def parse_auction(rows):
    """Date and Delivery Period are in UTC all year, so days on which the clocks change have 24 hours too.

    Prices are hourly. Agile follows half-hourly ones, so the two halves of an hour get the same price here.
    """
    hours = pd.to_datetime(rows["Date"].astype(str).str[:10], utc=True) + pd.to_timedelta(rows["Delivery Period"].str[:5] + ":00")
    prices = pd.Series(pd.to_numeric(rows["Price"], errors="coerce").to_numpy(), index=pd.DatetimeIndex(hours, name="start")).dropna()
    prices = prices[~prices.index.duplicated(keep="last")]
    return pd.concat([prices, prices.set_axis(prices.index + HALF_HOUR)]).sort_index().rename_axis("start")


def auction_since(day):
    """The hourly GB day-ahead auction at Nord Pool, from NESO, whose licence lets anyone use it."""
    return parse_auction(neso_sql(f'SELECT "Date", "Delivery Period", "Price" FROM "{AUCTION}" WHERE "Date" >= \'{pd.Timestamp(day):%Y-%m-%d}\' LIMIT 32000'))


def agile_without_vat(since, until):
    return agile_rates(agile_product(), REFERENCE_REGION, since, until)["value_exc_vat"]


def uncapped(starts):
    """The day-ahead price of half hours whose Agile price is at the cap, from the export prices of those days."""
    found = [
        day_ahead_from_export(agile_rates(EXPORT, REFERENCE_REGION, day, day + pd.Timedelta("1D"))["value_exc_vat"])
        for day in starts.tz_convert("UTC").normalize().unique()
    ]
    return pd.concat(found).reindex(starts).dropna()
