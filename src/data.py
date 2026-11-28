"""Загрузка исходных таблиц и разбиение по времени."""

from pathlib import Path

import pandas as pd


LOCAL_TIMEZONE = "Europe/Moscow"
VALIDATION_START = pd.Timestamp("2026-08-01", tz=LOCAL_TIMEZONE)
TEST_START = pd.Timestamp("2026-10-01", tz=LOCAL_TIMEZONE)


def load_occupancy(data_dir):
    """Прочитать все месячные файлы в один DataFrame."""
    files = sorted(Path(data_dir).glob("occupancy_*.parquet"))
    if not files:
        raise FileNotFoundError(f"Нет файлов occupancy_*.parquet в {data_dir}")
    return pd.concat([pd.read_parquet(file) for file in files], ignore_index=True)


def load_spots(data_dir):
    """Прочитать справочник парковок."""
    return pd.read_parquet(Path(data_dir) / "parking_spots.parquet")


def split_occupancy(occ):
    """Вернуть train, validation и test по общим датам для всех парковок."""
    time = occ["time"]
    train_occ = occ.loc[time < VALIDATION_START]
    val_occ = occ.loc[(time >= VALIDATION_START) & (time < TEST_START)]
    test_occ = occ.loc[time >= TEST_START]
    return train_occ, val_occ, test_occ


def prepare_data(data_dir):
    """Вернуть occ, spots, train_occ, val_occ и test_occ из локальных Parquet."""
    occ = load_occupancy(data_dir)
    spots = load_spots(data_dir)
    occ["time"] = occ["time"].dt.tz_convert(LOCAL_TIMEZONE)
    train_occ, val_occ, test_occ = split_occupancy(occ)
    return occ, spots, train_occ, val_occ, test_occ
