"""The shape of the day: how a half hour's residual load compares with the rest of its day, in Britain and in Germany.

The price of a half hour hangs on the hours around it. Storage buys in the lowest and sells in the highest, and a power
station that stops for two hours has to pay to start again. The trees see one half hour at a time, so this tells them
of its day. Nothing new is fetched: all of it comes from what the same run forecasts.
"""

import pandas as pd

# British ones are of the mean of two forecasts of residual load less nuclear power: of `demand` with the wind
# farms' own forecast, and of residual.py. German ones are of residual.py. `off` is how far the half hour is above the
# day's lowest in Britain, and from the day's mean in Germany. `before` and `after` are what it was and will be an hour
# away, less what it is, 0 at the ends of a run. `rank` is 0 for the day's lowest and 1 for its highest.
COLUMNS = ("gb_min", "gb_mean", "gb_off", "de_min", "de_mean", "de_off", "gb_before", "gb_after", "gb_rank")
NEEDED = ["de_mm", "gbn_mm"]
# A day here begins at 22:00 UTC, about when the auction's does. A run that ends just after has too little of the next.
BEGINS = pd.Timedelta("2h")
FEWEST = 8


def add(table, starts, run):
    """`table` with COLUMNS, from its inputs. `starts` is the start of each half hour, and `run` which rows are of one forecast.

    Where a past run lacks one of the two British forecasts, they are of the other alone.
    """
    table = table.drop(columns=[name for name in COLUMNS if name in table])
    if not set(NEEDED) <= set(table):
        return table
    british = pd.concat([table["demand"] - table["bm_wind"] - table["nuclear"], table["gbn_mm"] - table["nuclear"]], axis=1).mean(axis=1)
    starts = pd.DatetimeIndex(starts)
    # Its own index, as the same half hour is in many runs.
    rows = pd.DataFrame({"run": pd.Series(run).to_numpy(), "start": starts, "day": (starts + BEGINS).normalize(), "gb": british.to_numpy(), "de": table["de_mm"].to_numpy()})
    few = rows.groupby(["run", "day"])["start"].transform("size") < FEWEST
    rows.loc[few, "day"] -= pd.Timedelta("1D")
    days = rows.groupby(["run", "day"])
    gb, de = days["gb"], days["de"]
    in_order = rows.sort_values(["run", "start"])
    away = lambda steps: (in_order.groupby("run")["gb"].shift(steps) - in_order["gb"]).reindex(rows.index).fillna(0.0)
    found = pd.DataFrame(
        {
            "gb_min": gb.transform("min"),
            "gb_mean": gb.transform("mean"),
            "gb_off": rows["gb"] - gb.transform("min"),
            "de_min": de.transform("min"),
            "de_mean": de.transform("mean"),
            "de_off": rows["de"] - de.transform("mean"),
            "gb_before": away(2),
            "gb_after": away(-2),
            "gb_rank": ((gb.rank() - 1) / (gb.transform("size") - 1)).fillna(0.0),
        }
    )
    return table.assign(**{name: found[name].to_numpy() for name in COLUMNS})
