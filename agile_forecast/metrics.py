"""How good predictions were. The same sums for our tests and for comparisons.

A table has a row for each half hour of each forecast: `run`, `start`,
`hours_ahead`, `actual`, and a column for each forecaster named. Optionally
`<name>_low` and `<name>_high`. Prices are in pence per kWh.
"""

import numpy as np
import pandas as pd

from .prices import LONDON

WINDOW = 6  # half hours


def by_days_ahead(table, names):
    """Mean size of the error, and its root mean square, for each day ahead."""
    day = np.floor(table["hours_ahead"] / 24).astype(int) + 1
    rows = []
    for label, part in [(str(number), table[day == number]) for number in sorted(day.unique())] + [("all", table)]:
        row = {"days ahead": label, "half hours": len(part)}
        for name in names:
            error = part[name] - part["actual"]
            row |= {f"{name} MAE": error.abs().mean(), f"{name} RMSE": (error**2).mean() ** 0.5}
        rows.append(row)
    return pd.DataFrame(rows).set_index("days ahead")


def bias(table, names):
    """Above zero: predicted too dear."""
    return {name: (table[name] - table["actual"]).mean() for name in names}


def coverage(table, names):
    """The share of real prices inside the band, which should be about 0.8."""
    return {name: table["actual"].between(table[f"{name}_low"], table[f"{name}_high"]).mean() for name in names if f"{name}_low" in table}


def cost_of_window(table, names):
    """How much dearer, a kWh, the three hours each would have picked were than the day's cheapest three.

    Only days in London of which the forecast has every half hour count.
    """
    local = pd.DatetimeIndex(table["start"]).tz_convert(LONDON)
    rows = []
    for (run, day), part in table.groupby([table["run"].to_numpy(), local.normalize()]):
        whole = pd.date_range(day, day + pd.DateOffset(days=1), freq="30min", inclusive="left")
        if len(part) != len(whole):
            continue
        part = part.sort_values("start")
        means = {name: np.convolve(part[name].to_numpy(dtype=float), np.ones(WINDOW) / WINDOW, "valid") for name in ("actual", *names)}
        best = means["actual"].min()
        rows.append({"run": run, "day": day} | {name: means["actual"][means[name].argmin()] - best for name in names})
    return pd.DataFrame(rows, columns=["run", "day", *names])


def summary(table, names):
    windows = cost_of_window(table, names)
    days = pd.DatetimeIndex(table["start"]).tz_convert(LONDON).normalize().nunique()
    return "\n".join(
        [
            f"{table['run'].nunique()} forecasts, {days} days, {table['start'].nunique()} different half hours, "
            f"{len(table)} comparisons. Pence per kWh.",
            "",
            by_days_ahead(table, names).round(2).to_string(),
            "",
            "Average error (above zero is too dear): " + ", ".join(f"{name} {value:+.2f}" for name, value in bias(table, names).items()),
            "Real prices inside the band: " + ", ".join(f"{name} {value:.0%}" for name, value in coverage(table, names).items()),
            f"Extra cost of the three hours picked, over {len(windows)} days forecast: "
            + ", ".join(f"{name} {windows[name].mean():.2f}" for name in names),
        ]
    )
