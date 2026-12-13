"""Общие функции построения признаков для прогноза загрузки на 24 часа."""

import pandas as pd

from .data import TEST_START, VALIDATION_START


def _occupancy_grid(occ):
    data = occ[["time", "parking_id", "occupancy_rate"]].copy()
    data = data.sort_values("time")
    data["slot"] = data["time"].dt.ceil("30min")

    return data.pivot_table(
        index="slot", columns="parking_id", values="occupancy_rate", aggfunc="last"
    ).asfreq("30min")


def build_baseline_features(occ, *, include_test=False):
    """Построить train и val с признаками из исходного бейзлайна"""
    wide = _occupancy_grid(occ)

    df = pd.concat({
        "target": wide.stack(),
        "lag_24h": wide.shift(48).stack(),
        "lag_7d": wide.shift(336).stack(),
    }, axis=1).dropna(subset=['target']).reset_index()

    df["forecast_time"] = df["slot"] - pd.Timedelta(hours=24)
    df["hour"] = df["slot"].dt.hour
    df["day_of_week"] = df["slot"].dt.dayofweek

    train = df[df["slot"] < VALIDATION_START].copy()
    val = df[(df["forecast_time"] >= VALIDATION_START) & (df["slot"] < TEST_START)].copy()
    if include_test:
        test = df.loc[df["forecast_time"] >= TEST_START].copy()
        return train, val, test
    return train, val


def add_group1_features(occ, train, val):
    """Добавить статистики истории на момент выпуска каждого прогноза"""
    wide = _occupancy_grid(occ)
    last_24h = wide.rolling(48, min_periods=24)
    mean_24h = last_24h.mean()
    mean_3h = wide.rolling(6, min_periods=3).mean()

    history = pd.concat({
        "mean_24h": mean_24h.stack(),
        "std_24h": last_24h.std().stack(),
        "recent_change": (mean_3h - mean_24h).stack(),
    }, axis=1)
    history.index = history.index.set_names(["forecast_time", "parking_id"])
    keys = ["forecast_time", "parking_id"]
    return train.join(history, on=keys), val.join(history, on=keys)


def add_group2_features(occ, train, val):
    """Добавить медиану и размах загрузки за четыре прошлых недельных слота"""
    wide = _occupancy_grid(occ)
    weekly = pd.concat(
        [wide.shift(336 * week).stack() for week in range(1, 5)],
        axis=1,
    )
    enough_history = weekly.count(axis=1).ge(2)
    history = pd.DataFrame({
        "weekly_median_4": weekly.median(axis=1).where(enough_history),
        "weekly_range_4": (weekly.max(axis=1) - weekly.min(axis=1)).where(enough_history),
    })
    keys = ["slot", "parking_id"]
    return train.join(history, on=keys), val.join(history, on=keys)

def add_group3_features(train, val):
    """Добавить номер получасового слота внутри суток и недели"""
    train = train.copy()
    val = val.copy()

    for df in (train, val):
        slot = df["slot"]
        df["half_hour"] = slot.dt.hour * 2 + slot.dt.minute // 30
        df["slot_of_week"] = slot.dt.dayofweek * 48 + df["half_hour"]

    return train, val

import numpy as np
from sklearn.neighbors import NearestNeighbors

def add_group4_features(occ, spots, train, val):
    wide = _occupancy_grid(occ)
    coords = spots.set_index("id")[["latitude", "longitude"]]
    coords = coords.reindex(wide.columns).dropna()
    pool = coords.loc[coords.index.isin(train["parking_id"].unique())]

    search = NearestNeighbors(metric="haversine").fit(np.radians(pool))
    nearest = search.kneighbors(
        np.radians(coords), n_neighbors=min(6, len(pool)), return_distance=False
    )

    means = {}
    for parking_id, positions in zip(coords.index, nearest):
        neighbors = pool.index[positions]
        neighbors = neighbors[neighbors != parking_id][:5]
        means[parking_id] = wide[neighbors].mean(axis=1)

    history = (
        pd.DataFrame(means).stack()
        .rename("neighbors_mean")
        .rename_axis(["forecast_time", "parking_id"])
    )

    train = train.join(history, on=["forecast_time", "parking_id"])
    val = val.join(history, on=["forecast_time", "parking_id"])

    for df in (train, val):
        df["neighbor_gap"] = df["lag_24h"] - df["neighbors_mean"]

    return train, val

def add_group4_radius_features(occ, spots, train, val):
    """Добавить среднюю загрузку до пяти соседей в радиусе 1 км."""
    wide = _occupancy_grid(occ)
    coords = spots.set_index("id")[["latitude", "longitude"]]
    coords = coords.reindex(wide.columns).dropna()
    pool = coords.loc[coords.index.isin(train["parking_id"].unique())]

    search = NearestNeighbors(metric="haversine").fit(np.radians(pool))
    distances, positions = search.kneighbors(
        np.radians(coords), n_neighbors=min(6, len(pool))
    )
    distances *= 6_371_000  # Расстояния в метрах

    means = {}
    for parking_id, meters, indices in zip(coords.index, distances, positions):
        ids = pool.index[indices]
        neighbors = ids[(ids != parking_id) & (meters <= 1000)][:5]
        means[parking_id] = wide[neighbors].mean(axis=1)

    history = (
        pd.DataFrame(means).stack()
        .rename("neighbors_mean")
        .rename_axis(["forecast_time", "parking_id"])
    )

    keys = ["forecast_time", "parking_id"]
    train = train.join(history, on=keys)
    val = val.join(history, on=keys)

    for part in (train, val):
        part["neighbor_gap"] = part["lag_24h"] - part["neighbors_mean"]

    return train, val


def add_group5_features(occ, train, val):
    """Добавить признаки состояния парковки на момент выпуска прогноза"""
    wide = _occupancy_grid(occ)
    observed = wide.notna()

    # Доля доступных замеров с загрузкой от 90%
    full = wide.ge(90).astype(float).where(observed)
    full_share = full.rolling(48, min_periods=1).mean()

    # Доля всех получасовых слотов, в которых есть замер
    observed_share = observed.rolling(48, min_periods=1).sum() / 48
    previous_slot_was_empty = ~observed.any(axis=1)
    previous_slot_was_empty = previous_slot_was_empty.shift(1, fill_value=False)
    def count_unchanged(series):
        has_value = series.notna()

        same_as_previous = series.eq(series.shift(1))
        same_after_gap = previous_slot_was_empty & series.eq(series.shift(2))

        continues_run = (same_as_previous | same_after_gap).fillna(False)
        starts_run = has_value & ~continues_run

        run_id = starts_run.cumsum()
        run_length = has_value.astype(int).groupby(run_id).cumsum()
        return run_length.where(has_value)
    unchanged = wide.apply(count_unchanged)

    history = pd.concat({
        "full_share_24h": full_share.stack(),
        "observed_share_24h": observed_share.stack(),
        "unchanged_slots": unchanged.stack(),
    }, axis=1).rename_axis(["forecast_time", "parking_id"])

    keys = ["forecast_time", "parking_id"]
    return train.join(history, on=keys), val.join(history, on=keys)


"""Дополнения к features.py: календарь и длинные недельные профили."""
import holidays
import pandas as pd

from .features import _occupancy_grid


def add_group6_calendar(train, val, years=range(2025, 2028)):
    """Праздники и выходные по календарю РФ для целевого слота и для слота lag_7d."""
    days_off = set(holidays.country_holidays("RU", years=years).keys())

    def mark(df):
        df = df.copy()
        day = df["slot"].dt.date
        next_day = (df["slot"] + pd.Timedelta(days=1)).dt.date
        lag_day = (df["slot"] - pd.Timedelta(days=7)).dt.date
        df["is_holiday"] = day.isin(days_off).astype(int)
        df["is_day_off"] = ((df["day_of_week"] >= 5) | (df["is_holiday"] == 1)).astype(int)
        df["is_preholiday"] = next_day.isin(days_off).astype(int)
        # Если день lag_7d был праздником, lag_7d и недельные профили показывают другой режим
        df["lag_7d_was_holiday"] = lag_day.isin(days_off).astype(int)
        return df

    return mark(train), mark(val)


def add_group7_profiles(occ, train, val, weeks=8):
    """Среднее, медиана и разброс того же слота за последние `weeks` недель, плюс lag_14d."""
    wide = _occupancy_grid(occ)
    stacked = pd.concat(
        [wide.shift(336 * week).stack() for week in range(1, weeks + 1)], axis=1
    )
    enough = stacked.count(axis=1).ge(3)
    history = pd.DataFrame({
        f"weekly_median_{weeks}": stacked.median(axis=1).where(enough),
        f"weekly_mean_{weeks}": stacked.mean(axis=1).where(enough),
        f"weekly_std_{weeks}": stacked.std(axis=1).where(enough),
        "lag_14d": wide.shift(672).stack(),
    })
    history.index = history.index.set_names(["slot", "parking_id"])
    keys = ["slot", "parking_id"]
    return train.join(history, on=keys), val.join(history, on=keys)


def add_group8_parking_info(spots, train, val):
    """Добавить вместимость, тип парковки и наличие станции метро."""
    info = spots.set_index("id")[["common_spaces", "name_ru", "subway_ru"]].copy()

    info["common_spaces"] = info["common_spaces"].astype(float)
    info["is_intercept"] = info["name_ru"].str.contains(
        "перехватывающ", case=False, na=False
    ).astype(int)
    info["has_subway"] = info["subway_ru"].fillna("").str.strip().ne("").astype(int)

    info = info[["common_spaces", "is_intercept", "has_subway"]]

    return (
        train.join(info, on="parking_id", validate="m:1"),
        val.join(info, on="parking_id", validate="m:1"),
    )

def add_group9_profile_gap(occ, train, val):
    """Добавить отклонение от обычной загрузки и типичное изменение за сутки."""
    keys = ["forecast_time", "parking_id"]
    train_slots = train[keys].rename(columns={"forecast_time": "slot"})
    val_slots = val[keys].rename(columns={"forecast_time": "slot"})

    # Считаем недельную медиану для слота выпуска прогноза.
    train_profile, val_profile = add_group2_features(occ, train_slots, val_slots)

    train = train.copy()
    val = val.copy()

    for df, profile in [(train, train_profile), (val, val_profile)]:
        usual_now = profile["weekly_median_4"]
        df["current_gap"] = df["lag_24h"] - usual_now
        df["typical_change_24h"] = df["weekly_median_4"] - usual_now

    return train, val

def add_group10_features(occ, train, val):
    """Добавить дополнительные лаги и статистики за последние семь суток."""
    wide = _occupancy_grid(occ)

    # Недельные статистики на момент выпуска прогноза
    weekly = wide.rolling(336, min_periods=48)
    observed_share = wide.notna().rolling(336, min_periods=1).sum() / 336

    history = pd.concat({
        "lag_48h": wide.shift(48).stack(),
        "lag_72h": wide.shift(96).stack(),
        "mean_7d": weekly.mean().stack(),
        "std_7d": weekly.std().stack(),
        "observed_share_7d": observed_share.stack(),
    }, axis=1).rename_axis(["forecast_time", "parking_id"])

    keys = ["forecast_time", "parking_id"]
    train = train.join(history, on=keys)
    val = val.join(history, on=keys)

    # Разница между историческими значениями загруженности
    for part in (train, val):
        part["lag_24h_minus_7d"] = part["lag_24h"] - part["lag_7d"]
        part["trend_24h"] = part["lag_24h"] - part["lag_48h"]

    return train, val

def prepare_features(train_anomaly_occ, val_occ, test_occ, spots):
    """Подготовить train, val и test для прогноза на 24 часа."""
    columns = ["time", "parking_id", "occupancy_rate"]

    occ = pd.concat(
        [part[columns] for part in (train_anomaly_occ, val_occ, test_occ)],
        ignore_index=True,
    )

    occ["time"] = occ["time"].dt.tz_convert("Europe/Moscow")

    train, val, test = build_baseline_features(occ, include_test=True)
    evaluation = pd.concat([val, test], ignore_index=True)

    train, evaluation = add_group1_features(occ, train, evaluation)
    train, evaluation = add_group2_features(occ, train, evaluation)
    train, evaluation = add_group3_features(train, evaluation)
    train, evaluation = add_group4_radius_features(occ, spots, train, evaluation)
    train, evaluation = add_group6_calendar(train, evaluation)
    train, evaluation = add_group9_profile_gap(occ, train, evaluation)
    train, evaluation = add_group10_features(occ, train, evaluation)

    val = evaluation.loc[evaluation["slot"] < TEST_START].copy()
    test = evaluation.loc[evaluation["forecast_time"] >= TEST_START].copy()

    return train, val, test