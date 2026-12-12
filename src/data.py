"""Загрузка исходных таблиц и разбиение по времени."""

from pathlib import Path

import pandas as pd


LOCAL_TIMEZONE = "Europe/Moscow"
VALIDATION_START = pd.Timestamp("2026-08-01", tz=LOCAL_TIMEZONE)
TEST_START = pd.Timestamp("2026-10-01", tz=LOCAL_TIMEZONE)


def load_occupancy(data_dir):
    """Прочитать все месячные файлы в од DataFrame."""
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


def prepare_forecast_data(data_dir):
    """Вернуть очищенные occ, spots, train, val и test для прогнозирования.

    Список исключаемых парковок определяется только по допустимым замерам train.
    Недопустимая загруженность остаётся пропуском, исходные времена сохраняются.
    """
    occ, spots, train_occ, _, _ = prepare_data(data_dir)
    valid_train = train_occ.loc[train_occ["occupancy_rate"].between(0, 100)]
    summary = valid_train.groupby("parking_id")["occupancy_rate"].agg(["min", "max"])
    drop_ids = summary.index[summary["min"].eq(100) & summary["max"].eq(100)]

    occ = occ.loc[~occ["parking_id"].isin(drop_ids)].copy()
    rate = occ["occupancy_rate"]
    occ["occupancy_rate"] = rate.where(rate.between(0, 100))
    return occ, spots, *split_occupancy(occ)


def preprocess_eda(train_occ, val_occ, test_occ):
    """Вернуть train_eda_occ, val_occ и test_occ после очистки из 01_eda.

    Отрицательную загруженность и всплеск спецмест исправляем только на train.
    Парковки с постоянными 100% определяем по train и исключаем из всех частей.
    Исходные таблицы не меняются; исходные индексы и порядок строк сохраняются.

    ВАЖНО: заполнение отрицательных значений ретроспективное: использует
    следующий замер и медианы по всему train. Для признаков прогноза в прошлом
    понадобится отдельная обработка, использующая только доступную историю.
    """
    train_eda_occ = train_occ.copy()

    # Одиночные минусы: среднее допустимых соседей через 20–40 минут.
    ordered = train_eda_occ.sort_values(["parking_id", "time"])
    time = ordered["time"]
    rate = ordered["occupancy_rate"]
    grouped = ordered.groupby("parking_id")
    previous = grouped["occupancy_rate"].shift(1)
    following = grouped["occupancy_rate"].shift(-1)
    before = grouped["time"].diff().dt.total_seconds() / 60
    after = -grouped["time"].diff(-1).dt.total_seconds() / 60
    single = (
        (rate < 0)
        & previous.between(0, 100)
        & following.between(0, 100)
        & before.between(20, 40)
        & after.between(20, 40)
    )

    # Остальные минусы: медиана парковки, дня недели и получасового слота.
    # Статистику считаем до исправлений, как в ноутбуке.
    slot = time.dt.hour * 2 + time.dt.minute // 30
    valid = rate.where(rate.between(0, 100))
    median = valid.groupby(
        [ordered["parking_id"], time.dt.dayofweek, slot]
    ).transform("median")
    rest = (rate < 0) & ~single & median.notna()
    fixed = pd.concat(
        [(previous[single] + following[single]) / 2, median[rest]]
    )
    train_eda_occ.loc[fixed.index, "occupancy_rate"] = fixed
    # Если допустимых соседей и медианы нет, минус остаётся, как в EDA.

    # Один список постоянных 100% парковок, рассчитанный только по train.
    summary = train_eda_occ.groupby("parking_id")["occupancy_rate"].agg(
        ["min", "max"]
    )
    drop_ids = summary.index[(summary["min"] == 100) & (summary["max"] == 100)]
    train_eda_occ = train_eda_occ.loc[
        ~train_eda_occ["parking_id"].isin(drop_ids)
    ].copy()
    val_occ = val_occ.loc[~val_occ["parking_id"].isin(drop_ids)].copy()
    test_occ = test_occ.loc[~test_occ["parking_id"].isin(drop_ids)].copy()

    # Всплеск спецмест: парковка 71, 16–18 июня 2026, значения выше 9000.
    around = (train_eda_occ["parking_id"] == 71) & train_eda_occ["time"].between(
        "2026-06-16", "2026-06-19", inclusive="left"
    )
    spaces = train_eda_occ.loc[around, "free_handicapped_spaces"]
    bad = spaces > 9000
    train_eda_occ.loc[spaces.index[bad], "free_handicapped_spaces"] = (
        spaces[~bad].median()
    )
    return train_eda_occ, val_occ, test_occ


def preprocess_anomalies(train_eda_occ, val_occ, test_occ):
    """Заглушка: позже вернёт train_anomaly_occ, val_occ и test_occ."""
    raise NotImplementedError("Удаление аномалий пока не реализовано.")
