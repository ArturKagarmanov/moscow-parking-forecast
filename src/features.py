"""Общие функции построения признаков для прогноза загрузки на 24 часа."""

import pandas as pd

from .data import TEST_START, VALIDATION_START


def build_features(occ):
    """Построить train и val на подготовленных замерах по правилам бейзлайна."""
    data = occ[["time", "parking_id", "occupancy_rate"]].copy()
    data = data.sort_values("time")
    data["slot"] = data["time"].dt.ceil("30min")

    wide = data.pivot_table(
        index="slot", columns="parking_id", values="occupancy_rate", aggfunc="last"
    ).asfreq("30min")

    df = pd.concat({
        "target": wide.stack(),
        "lag_24h": wide.shift(48).stack(),
        "lag_7d": wide.shift(336).stack(),
    }, axis=1).dropna().reset_index()

    df["forecast_time"] = df["slot"] - pd.Timedelta(hours=24)
    df["hour"] = df["slot"].dt.hour
    df["day_of_week"] = df["slot"].dt.dayofweek

    train = df[df["slot"] < VALIDATION_START].copy()
    val = df[(df["forecast_time"] >= VALIDATION_START) & (df["slot"] < TEST_START)].copy()
    return train, val


def prepare_features(train_anomaly_occ, val_occ, test_occ):
    """Заглушка: позже вернёт train_occ, val_occ и test_occ с признаками."""
    raise NotImplementedError("Построение признаков пока не реализовано.")
