# moscow-parking-forecast

Прогноз загруженности парковок Москвы на 30 минут вперёд.

Целевая переменная — процент занятых обычных парковочных мест.

1. [Разведочный анализ](notebooks/01_eda.ipynb) — покрытие, качество данных и динамика загруженности.
2. [Подготовка признаков](notebooks/02_features.ipynb) — формирование таргета и признаков.
3. [Обучение и оценка](notebooks/03_training_and_evaluation.ipynb) — настройка модели и проверка на отложенном периоде.

## Как открыть ноутбуки

Создайте локальную папку `data/` в корне проекта. Скачайте в неё файлы `occupancy_*.parquet` и `parking_spots.parquet` из папки `data/` исходного репозитория. [Moscow Parking Occupancy, Danil Matrosov](https://github.com/matrosovcmtn/moscow-parking-occupancy)

Из корня проекта выполните:

```bash
python -m pip install -r requirements.txt
python -m jupyter lab
```

Границы разбиения по московскому времени заданы в [`src/data.py`](src/data.py). Откройте `01_eda.ipynb`, чтобы начать с обучающего периода.


## Преодбработка

Текущий этап: EDA

Что сейчас использовать для получение преобработанного train:

```python
from src.data import prepare_data, preprocess_eda

# Загрузка и разбиение
occ, spots, train_occ, val_occ, test_occ = prepare_data(project_root / "data")

# Обработка из EDA
train_eda_occ, val_occ, test_occ = preprocess_eda(train_occ, val_occ, test_occ)
```