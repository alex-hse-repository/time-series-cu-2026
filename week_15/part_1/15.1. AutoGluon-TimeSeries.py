# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: "Python (ts-cu-2026 \xB7 week 15)"
#     language: python
#     name: ts-cu-2026-week15
# ---

# %%
import os
import sys

# Проверяем, запущен ли ноутбук в среде Google Colab
if "google.colab" in sys.modules:
    # !pip install uv -q
    # !wget https://raw.githubusercontent.com/alex-hse-repository/time-series-cu-2026/refs/heads/main/week_15/pyproject.toml -q
    # !uv pip install -r pyproject.toml --group autogluon --system -q
    os.kill(os.getpid(), 9)  # force runtime restart

# %% [markdown]
# # AutoGluon-TimeSeries
#
# Любой AutoML-фреймворк для рядов можно разобрать по пяти вопросам:
#
# | Вопрос | AutoGluon |
# |---|---|
# | Пространство поиска | зоопарк готовых моделей: статистические (ETS, Theta, ...), табличные (LightGBM на лагах), нейросетевые (DeepAR, PatchTST, TFT, ...), предобученные (Chronos, Toto) |
# | Валидация | последние `prediction_length` точек каждого ряда (одно или несколько окон) |
# | Стратегия поиска | каждая модель обучается с дефолтными гиперпараметрами из пресета, опционально — HPO; поверх — жадный взвешенный ансамбль |
# | Бюджет | `time_limit` на весь `fit` |
# | Результат | лидерборд всех моделей, ансамбль с весами, вероятностный прогноз (квантили) |
#
# Главная идея AutoGluon — не искать одну лучшую модель, а обучить набор сильных разнородных моделей и
# смешать их прогнозы.
#
# Нам понадобятся всего два класса:
#
# - `TimeSeriesDataFrame` — контейнер для рядов;
# - `TimeSeriesPredictor` — обучение и перебор моделей.

# %% [markdown]
# ## Загрузка данных (`TimeSeriesDataFrame`)

# %%
import pandas as pd
from autogluon.timeseries import TimeSeriesDataFrame

# %% [markdown]
# Для примера используем 200 почасовых рядов из M4 Hourly.
#
# Формат данных — long-таблица:
# - `item_id` — идентификатор ряда;
# - `timestamp` — временная метка;
# - `target` — значение ряда.
#
# Дополнительные колонки (ковариаты) задаются в той же таблице — см. раздел «Для самостоятельного изучения».

# %%
df = pd.read_csv("https://autogluon.s3.amazonaws.com/datasets/timeseries/m4_hourly_subset/train.csv")
df.head()

# %%
train_data = TimeSeriesDataFrame.from_data_frame(
    df,
    id_column="item_id",
    timestamp_column="timestamp"
)
train_data.head()

# %% [markdown]
# `TimeSeriesDataFrame` наследуется от `pd.DataFrame`: доступны все методы pandas плюс методы для работы с рядами.

# %%
train_data.info()

# %%
train_data.num_items # Количество рядов в датасете

# %%
train_data.num_timesteps_per_item() # Длина рядов

# %% [markdown]
# `train_test_split` отрезает последние `prediction_length` точек каждого ряда: `train` — ряды без них,
# `test` — ряды целиком.

# %%
train, test = train_data.train_test_split(prediction_length=48) # Time Series Split: train_data[:-prediction_length], train_data

# %%
train.tail()

# %%
test.tail()

# %% [markdown]
# ## Перебор моделей (`TimeSeriesPredictor.fit`)

# %%
from autogluon.timeseries import TimeSeriesPredictor

# %% [markdown]
# Метрика — MASE с сезонностью 24 (AutoGluon выводит её из частоты ряда). В логах и лидербордах AutoGluon все метрики
# приведены к виду «больше — лучше», поэтому MASE там со знаком минус.

# %%
predictor = TimeSeriesPredictor(
    prediction_length=48, # Горизонт прогнозирования, по дефолту валидация на последнем фолде
    path="ag_models/m4-hourly", # Сюда сохраняем обученные модели
    target="target",
    eval_metric="MASE", # Метрика для оптимизации
)

# %% [markdown]
# Пресет задаёт пространство поиска и протокол валидации:
#
# | Пресет | Модели | Валидация |
# |---|---|---|
# | `medium_quality` | `light`: статистические + табличные + небольшие предобученные (Chronos-2 small, Toto) | 1 окно |
# | `high_quality` | `default`: + AutoETS, DeepAR, TFT, Chronos-2 (в т.ч. дообучение) | 1 окно |
# | `best_quality` | `default` | несколько окон (`auto`) |
#
# **Валидация.** По умолчанию модели сравниваются на одном окне — последних `prediction_length` точках train.
# Это шумная оценка, а по ней выбираются модели и веса ансамбля. `num_val_windows=k` — бэктест на `k` окнах,
# сдвинутых на `val_step_size`; цена — в `k` раз больше обучений. `refit_every_n_windows` — как часто переобучать
# модели между окнами.

# %%
predictor.fit(
    train_data,
    presets="medium_quality", # Выбираем множество моделей
    time_limit=600, # Ограничиваем время перебора
    num_val_windows=1, # Default: валидация на 1 фолде
    val_step_size=48, # Default: сдвиг между окнами = горизонт предсказания
    enable_ensemble=True, # Default: замешиваем лучшие модели
    random_seed=123 # Кто бы знал почему не 42....
)

# %% [markdown]
# Ансамбль — взвешенное среднее прогнозов моделей. Веса подбираются жадно (Caruana ensemble selection): на каждом шаге
# в ансамбль добавляется модель, сильнее всего улучшающая валидационную метрику; модель может войти несколько раз.

# %%
predictor.info()["model_info"]["WeightedEnsemble"]["model_weights"]

# %% [markdown]
# ## Получение предсказаний (`TimeSeriesPredictor.predict`)
#
# По умолчанию используется лучшая модель на валидации. Прогноз вероятностный: кроме среднего, модель выдаёт
# квантили (по умолчанию 0.1, …, 0.9).

# %%
predictions = predictor.predict(train_data) # Как рисуются квантили -- зависит от модели(naive, ML, stat, DL)
predictions.head()

# %% [markdown]
# Отрисуем предсказания и тестовые данные (`test.csv` — те же ряды, продлённые на 48 точек).

# %%
import matplotlib.pyplot as plt

test_data = TimeSeriesDataFrame.from_path("https://autogluon.s3.amazonaws.com/datasets/timeseries/m4_hourly_subset/test.csv")
predictor.plot(test_data, predictions, quantile_levels=[0.1, 0.9], max_history_length=200, max_num_item_ids=4);

# %% [markdown]
# ## Оценка качества на произвольной выборке (`TimeSeriesPredictor.leaderboard`)
#
# `leaderboard(data)` — все обученные модели: `score_val` — качество на валидационном окне
# (по нему выбирают модель и строят ансамбль), `score_test` — на переданных данных.

# %%
predictor.leaderboard(
    data=test_data,
    cutoff=-48, # Качество на последнем фолде
    extra_metrics=["MAE", "MAPE"],
)

# %% [markdown]
# # Варианты перебора

# %% [markdown]
# ### 1. Пресет
#
# Разобран выше: `presets="medium_quality"` / `"high_quality"` / `"best_quality"`.

# %% [markdown]
# ### 2. Конкретные модели + конкретные гиперпараметры
#
# `hyperparameters` — словарь «тип модели → гиперпараметры». Список словарей обучает несколько вариантов одной
# модели, `ag_args.name_suffix` различает их в лидерборде.
#
# Chronos-Bolt — трансформер, предобученный на большом корпусе рядов:
# - zero-shot: модель не обучается на наших данных, а прогнозирует по контексту каждого ряда;
# - дообучение (`fine_tune=True`): несколько шагов градиента на наших рядах.

# %%
predictor = TimeSeriesPredictor(
    prediction_length=48, # Горизонт прогнозирования, по дефолту валидация на последнем фолде
    path="ag_models/m4-hourly-2", # Сюда сохраняем обученные модели
    target="target",
    eval_metric="MASE", # Метрика для оптимизации
)

predictor.fit( # Будет обучатсья 5 моделй
    train_data=train_data,
    hyperparameters={
        "Chronos": [
            {"model_path": "bolt_small", "ag_args": {"name_suffix": "ZeroShot"}},
            {"model_path": "bolt_small", "fine_tune": True, "ag_args": {"name_suffix": "FineTuned"}},
        ],
        "DeepAR": {},
        "Theta": [
            {"decomposition_type": "additive"},
            {"seasonal_period": 1},
        ],
    },
    time_limit=600,
    enable_ensemble=False,
)

# %% [markdown]
# ### 3. Конкретные модели + случайные гиперпараметры из пространства (HPO)
#
# Вместо значения гиперпараметра передаём пространство (`space.Categorical`, `space.Int`, `space.Real`) и
# `hyperparameter_tune_kwargs`: число попыток и стратегию поиска. Каждая попытка — отдельная модель в лидерборде.

# %%
from autogluon.common import space

predictor = TimeSeriesPredictor(
    prediction_length=48, # Горизонт прогнозирования, по дефолту валидация на последнем фолде
    path="ag_models/m4-hourly-3", # Сюда сохраняем обученные модели
    target="target",
    eval_metric="MASE", # Метрика для оптимизации
)

predictor.fit(
    train_data,
    hyperparameters={
        "DeepAR": {
            "hidden_size": space.Int(20, 100),
            "dropout_rate": space.Categorical(0.1, 0.3),
        },
    },
    hyperparameter_tune_kwargs={
        "num_trials": 10, # Будет перебирваться 10 рандомных моделей из заданного пространства
        "scheduler": "local",
        "searcher": "random",
    },
    time_limit=600,
    enable_ensemble=False,
)

# %% [markdown]
# ## Итоги
#
# - AutoGluon — это пресет моделей + ансамбль. Основной рычаг — состав `hyperparameters` и бюджет `time_limit`;
#   HPO отдельных моделей — второстепенный.
# - Лидерборд показывает `score_val` и `score_test` рядом: выбор модели по одному окну валидации шумный,
#   несколько окон (`num_val_windows`) делают выбор устойчивее ценой времени.
# - Предобученные модели встроены в тот же интерфейс: их можно сравнивать и смешивать с обычными моделями.

# %% [markdown]
# ## Для самостоятельного изучения
#
# Ковариаты передаются колонками того же `TimeSeriesDataFrame`:
#
# ```python
# predictor = TimeSeriesPredictor(prediction_length=H, known_covariates_names=["holiday", "temperature"])
# predictor.fit(train_with_covariates)
# future = predictor.make_future_data_frame(train_with_covariates)  # каркас item_id × timestamp на горизонт
# predictor.predict(train_with_covariates, known_covariates=future_with_covariates)
# ```
#
# - статические признаки рядов: `TimeSeriesDataFrame(..., static_features=df_static)`;
# - `predictor.refit_full()` — переобучить выбранные модели на train + валидации;
# - `predictor.feature_importance(test_data)` — важность ковариат через перестановки;
# - `predictor.backtest_predictions(...)` — прогнозы на нескольких окнах бэктеста.
