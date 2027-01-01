"""What AgilePredict does at each update, from its stored inputs to its day-ahead prices.

Copied from https://github.com/fboundy/agile_predict, branch deploy/full-fr-eu,
commit f260833, which is what its site runs (main is behind it). From the files
prices/forecast_features.py, prices/management/commands/update.py and
config/utils.py. MIT licence, in LICENSE.

Only what the forecast does not depend on is left out: the database, the plots,
the cross-validation score that its site shows, the reasons it gives for each
price, and its band: model.py has one of ours. Keep it the same as the original.
tests/test_agilepredict.py checks it against what the original gave.
"""

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import ExtraTreesRegressor

# Its set `full_fr_eu`, in use on its site since 13 December 2026, and with residual demand since the 22nd.
FEATURES = [
    "solar", "emb_wind", "demand",
    "peak", "time",
    "days_ago", "weekend", "bank_holiday",
    "dispatchable_capacity",
    "fr_wind", "fr_rad",
    "nuclear", "gas_ttf",
    "fr_nuclear", "eu_wind_cf", "resid_demand",
]  # fmt: skip
MAX_DAYS = 60
MIN_FORECAST_ROWS = 200

EXTRA_TREES_REGRESSOR_PARAMS = {
    "n_estimators": 700,
    "min_samples_leaf": 4,
    "max_features": "sqrt",
    "random_state": 42,
    "n_jobs": 1,
}
CATBOOST_PARAMS = {
    "iterations": 500,
    "learning_rate": 0.05,
    "depth": 6,
    "l2_leaf_reg": 3,
    "random_seed": 42,
    "verbose": 0,
    # Ours: one core, and nothing written beside the program.
    "thread_count": 1,
    "allow_writing_files": False,
}
LGBM_PARAMS = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 5,
    "num_leaves": 31,
    "min_child_samples": 5,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "reg_lambda": 3,
    "random_state": 42,
    "n_jobs": 1,
    "verbose": -1,
}

SCHEDULED_UPDATE_HOURS = frozenset({4, 5, 6, 10, 11, 15, 16, 21, 22})
SCHEDULED_SLOT_MINUTE = 15
SCHEDULED_SLOT_TOLERANCE_MINUTES = 45


# ------------------------------------------------------------ config/utils.py


def pick_near_demand(releases):
    """One figure for each half hour from all of Elexon's releases of the day so far, in the order that it sends them.

    The original means to take the newest but sorts by time alone, and not stably, so what is left is of any release. This
    does the same, sort included.
    """
    demand = releases.set_index("start")["demand"].sort_index()
    return demand[~demand.index.duplicated()]


def gas_ttf_at(created_at, gas_history):
    """The last figure of Yahoo's, by the time that it gives with it. That is the price of the moment if today has one, and else the last close."""
    gas = gas_history[gas_history.index <= created_at]
    if len(gas) == 0:
        return float(gas_history.iloc[0])
    return float(gas.iloc[-1])


def combine_demand(demand):
    """Mean of Elexon NDF and NESO's 14-day demand forecast per slot. Elexon NDF publishes 0 for
    some slots (Dec 2026); averaged in, a 0 halved demand or zeroed it where NESO had no value yet."""
    return demand.where(demand > 0).mean(axis=1).interpolate().bfill()


# ------------------------------------------------------------ prices/forecast_features.py


def _bank_holiday_series(idx, bank_holidays):
    gb_dates = idx.tz_convert("GB").normalize().strftime("%Y-%m-%d")
    return pd.Series(gb_dates.isin(bank_holidays).astype(int), index=idx)


def _add_residual_demand(df):
    df["resid_demand"] = df["demand"] - df["bm_wind"] - df["nuclear"]  # demand is NESO's ND, already net of embedded wind and solar
    return df


def add_derived_features(df, bank_holidays, now):
    df = df.copy()
    df["weekend"] = (df.index.day_of_week >= 5).astype(int)
    df["bank_holiday"] = _bank_holiday_series(df.index, bank_holidays)
    df["time"] = df.index.tz_convert("GB").hour + df.index.minute / 60
    df["days_ago"] = (now - df["created_at"]).dt.total_seconds() / 3600 / 24
    df["dt"] = (df.index - df["created_at"]).dt.total_seconds() / 3600 / 24
    df["peak"] = ((df["time"] >= 16) & (df["time"] < 19)).astype(float)
    return _add_residual_demand(df)


def add_latest_forecast_features(fc, bank_holidays, now):
    fc = fc.copy()
    fc["weekend"] = (fc.index.day_of_week >= 5).astype(int)
    fc["bank_holiday"] = _bank_holiday_series(fc.index, bank_holidays)
    fc["days_ago"] = 0
    fc["time"] = fc.index.tz_convert("GB").hour + fc.index.minute / 60
    fc["dt"] = (fc.index - now).total_seconds() / 86400
    fc["peak"] = ((fc["time"] >= 16) & (fc["time"] < 19)).astype(float)
    return _add_residual_demand(fc)


def build_forecast_frame(forecast_data, forecasts, bank_holidays, now):
    """`forecast_data` has the inputs of every forecast, with `forecast_id` and `date_time` in UTC. `forecasts` has each one's `id` and `name`."""
    ff = forecasts.copy().set_index("id").sort_index()
    ff["created_at"] = pd.to_datetime(ff["name"]).dt.tz_localize("GB")
    ff["date"] = ff["created_at"].dt.tz_convert("GB").dt.normalize()
    ff["ag_start"] = ff["created_at"].dt.normalize() + pd.Timedelta(hours=22)
    ff["ag_end"] = ff["created_at"].dt.normalize() + pd.Timedelta(hours=46)

    df = (forecast_data.merge(ff, right_index=True, left_on="forecast_id")).set_index("date_time")
    return add_derived_features(df, bank_holidays, now), ff


def is_scheduled_forecast_name(name):
    """True if a forecast name ('YYYY-MM-DD HH:MM', GB time) falls within a scheduled update slot."""
    ts = pd.Timestamp(name)
    if ts.hour not in SCHEDULED_UPDATE_HOURS:
        return False
    return 0 <= ts.minute - SCHEDULED_SLOT_MINUTE < SCHEDULED_SLOT_TOLERANCE_MINUTES


def keep_forecasts(forecasts, now, max_days=MAX_DAYS):
    """What is left of the past forecasts after the clean-up at the start of `update`: those of the last 60 days made at a scheduled time.

    It comes before one is chosen for each day, so on the oldest day a later one can take the place of one just too old.
    `max_days` is not AgilePredict's: it always keeps 60 days.
    """
    made = pd.to_datetime(forecasts["name"]).dt.tz_localize("GB")
    return forecasts[((now - made).dt.days < max_days) & forecasts["name"].map(is_scheduled_forecast_name)]


def select_daily_training_forecasts(forecasts):
    forecasts = forecasts.copy()
    forecasts["dt1600"] = (
        (forecasts["date"] + pd.Timedelta(hours=16, minutes=15) - forecasts["created_at"].dt.tz_convert("GB"))
        .dt.total_seconds()
        .abs()
    )
    return forecasts.sort_values("dt1600").drop_duplicates("date").sort_index().drop(["date", "dt1600"], axis=1)


def build_training_data(df, training_forecasts, prices, features, max_days):
    train_X = df[df["forecast_id"].isin(training_forecasts.index)]
    train_X = train_X[train_X["days_ago"] < max_days]
    train_X = train_X[(train_X.index >= train_X["ag_start"]) & (train_X.index < train_X["ag_end"])][features]
    train_X = train_X.merge(prices["day_ahead"], left_index=True, right_index=True)
    train_y = train_X.pop("day_ahead")
    return train_X, train_y


# ------------------------------------------------------------ prices/management/commands/update.py


class MedianImputedModel:
    """Wraps a sklearn model that doesn't handle NaN, filling with training-set medians."""

    def __init__(self, model, fill_values):
        self.model = model
        self.fill_values = fill_values

    def predict(self, X):
        return self.model.predict(pd.DataFrame(X).fillna(self.fill_values))


def sample_weights(train_y):
    _z = (train_y - train_y.mean()) / train_y.std()
    return np.maximum(1.0, _z.abs())


def fit_day_ahead_ensemble(train_X, train_y, sample_weights, forest=EXTRA_TREES_REGRESSOR_PARAMS):
    """`forest` is not AgilePredict's: it always has the same parameters."""
    cat = CatBoostRegressor(**CATBOOST_PARAMS)
    cat.fit(train_X, train_y, sample_weight=sample_weights)

    lgbm = LGBMRegressor(**LGBM_PARAMS)
    lgbm.fit(train_X, train_y, sample_weight=sample_weights)

    col_medians = train_X.median()
    et = ExtraTreesRegressor(**forest)
    et.fit(train_X.fillna(col_medians), train_y, sample_weight=sample_weights)
    return [cat, lgbm, MedianImputedModel(et, col_medians)]


def predict_day_ahead_ensemble(models, features):
    preds = np.column_stack([m.predict(features) for m in models])
    return preds.mean(axis=1)


def carry_last_miss(prices, index, model):
    """Correction to add to the forecast after the last confirmed price.

    0.4 x the model's mean miss over the last 3 h of confirmed prices, fading with a 48 h time constant. `model` is the
    uncorrected output of the latest forecast made 40-72 h before confirmed prices end, i.e. before that auction's results.
    """
    correction = pd.Series(0.0, index=index)
    end = prices.index[-1] + pd.Timedelta("30min")
    model = model[(model.index >= end - pd.Timedelta(hours=3)) & (model.index < end)]
    miss = (prices.reindex(model.index) - model).dropna()
    if len(miss) < 6:
        return correction
    hours = (index - end).total_seconds() / 3600
    correction[hours >= 0] = 0.4 * miss.mean() * np.exp(-hours[hours >= 0] / 48)
    return correction
