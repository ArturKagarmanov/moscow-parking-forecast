"""Загрузка исходных таблиц и разбиение по времени."""

from pathlib import Path

import pandas as pd


VALIDATION_START = pd.Timestamp("2026-08-01", tz="Europe/Moscow")
TEST_START = pd.Timestamp("2026-10-01", tz="Europe/Moscow")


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
