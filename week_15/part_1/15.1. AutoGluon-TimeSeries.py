# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.4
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
# | Пространство поиска | зоопарк готовых моделей: статистические (ETS, Theta, ...), табличные (LightGBM на лагах), нейросетевые (DeepAR, PatchTST, TFT, ...), предобученные (Chronos-2, Toto) |
# | Валидация | последние `prediction_length` точек каждого ряда (одно или несколько окон) |
# | Стратегия поиска | каждая модель обучается с дефолтными гиперпараметрами из пресета, опционально — HPO; поверх — жадный взвешенный ансамбль |
# | Бюджет | `time_limit` на весь `fit` |
# | Результат | лидерборд всех моделей, ансамбль с весами, вероятностный прогноз (квантили) |
#
# Главная идея AutoGluon — не искать одну лучшую модель, а обучить набор сильных разнородных моделей и
# смешать их прогнозы.

# %%
import time
import warnings

import matplotlib.pyplot as plt
import pandas as pd
import torch
from autogluon.common import space
from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor
from autogluon.timeseries.configs.hyperparameter_presets import get_hyperparameter_presets

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
SEED = 0

# %% [markdown]
# ## 1. Данные
#
# 200 почасовых рядов из M4 Hourly, горизонт прогноза — 48 часов. Последние 48 точек каждого ряда — holdout,
# AutoGluon их не видит. Формат AutoGluon — long-таблица `item_id × timestamp → target` (`TimeSeriesDataFrame`,
# наследник `pd.DataFrame`).

# %%
H = 48
TIME_LIMIT = 300  # секунд на один fit

df = pd.read_csv("https://autogluon.s3.amazonaws.com/datasets/timeseries/m4_hourly_subset/test.csv")
full = TimeSeriesDataFrame.from_data_frame(df, id_column="item_id", timestamp_column="timestamp")
train, _ = full.train_test_split(prediction_length=H)  # train = full без последних H точек каждого ряда

print(f"рядов: {full.num_items}, длина: {full.num_timesteps_per_item().min()}–{full.num_timesteps_per_item().max()}")
full.head()

# %% [markdown]
# Метрика — MASE с сезонностью 24 (AutoGluon выводит её из частоты). В лидербордах AutoGluon все метрики
# приведены к виду «больше — лучше», поэтому MASE там со знаком минус.
#
# Все результаты складываем в одну таблицу.

# %%
results = {}


def fit_and_score(name, **fit_kwargs):
    """Обучает TimeSeriesPredictor, записывает MASE на holdout и время, возвращает predictor."""
    predictor = TimeSeriesPredictor(prediction_length=H, eval_metric="MASE", path=f"ag_models/{name}", verbosity=0)
    start = time.perf_counter()
    predictor.fit(train, random_seed=SEED, **fit_kwargs)
    seconds = time.perf_counter() - start
    mase = -predictor.evaluate(full)["MASE"]  # прогноз от конца train, сравнение с последними H точками full
    results[name] = {"MASE": mase, "время fit, с": seconds, "лучшая модель": predictor.model_best}
    return predictor


def show_results():
    return pd.DataFrame(results).T.astype({"MASE": float, "время fit, с": float}).round(3)


# %% [markdown]
# ## 2. Планка: сезонный наивный прогноз
#
# Прогноз = значение сутки назад. Это тоже модель AutoGluon, обучаем её тем же `fit`.

# %%
fit_and_score("сезонный наивный", hyperparameters={"SeasonalNaive": {}})
show_results()

# %% [markdown]
# ## 3. Запуск из коробки: пресет
#
# Пресет задаёт пространство поиска и протокол валидации:
#
# | Пресет | Модели | Валидация |
# |---|---|---|
# | `medium_quality` | `light`: статистические + табличные + небольшие предобученные | 1 окно |
# | `high_quality` | `default`: + AutoETS, DeepAR, TFT, Chronos-2 (в т.ч. дообучение) | 1 окно |
# | `best_quality` | `default` | несколько окон (`auto`) |
#
# Состав набора `light`:

# %%
get_hyperparameter_presets()["light"]

# %% [markdown]
# Предобученные модели (Chronos-2, Toto) разберём отдельно в разделе 6, здесь их исключаем.

# %%
FOUNDATION = ["Chronos2", "Toto2"]

predictor = fit_and_score(
    "medium_quality", presets="medium_quality", time_limit=TIME_LIMIT, excluded_model_types=FOUNDATION
)
show_results()

# %% [markdown]
# **Что нашёл поиск.** `leaderboard(full)` — все обученные модели: `score_val` — качество на валидационном окне
# (по нему выбирают модель и строят ансамбль), `score_test` — на holdout.

# %%
leaderboard = predictor.leaderboard(full)
leaderboard[["model", "score_test", "score_val", "fit_time_marginal", "pred_time_test"]].round(3)

# %% [markdown]
# Ансамбль — взвешенное среднее прогнозов моделей. Веса подбираются жадно (Caruana ensemble selection): на каждом шаге
# в ансамбль добавляется модель, сильнее всего улучшающая валидационную метрику; модель может войти несколько раз.

# %%
predictor.info()["model_info"]["WeightedEnsemble"]["model_weights"]

# %% [markdown]
# Прогноз вероятностный: кроме среднего, каждая модель выдаёт квантили (по умолчанию 0.1, …, 0.9).

# %%
predictions = predictor.predict(train)
predictions.head()

# %%
predictor.plot(full, predictions, quantile_levels=[0.1, 0.9], max_history_length=240, item_ids=full.item_ids[::50]);

# %% [markdown]
# ## 4. Управляем пространством поиска
#
# ### 4.1. Свой набор моделей
#
# `hyperparameters` — словарь «тип модели → гиперпараметры». Список словарей обучает несколько вариантов одной
# модели. Добавим нейросетевые модели и вариант LightGBM без суточного дифференцирования (по умолчанию
# `RecursiveTabular` применяет `differences=[24]`).

# %%
hyperparameters = {
    "SeasonalNaive": {},
    "AutoETS": {},
    "RecursiveTabular": [
        {},
        {"differences": [], "ag_args": {"name_suffix": "NoDiff"}},
    ],
    "DirectTabular": {},
    "PatchTST": {},
    "DeepAR": {},
}
predictor_custom = fit_and_score("свой набор моделей", hyperparameters=hyperparameters, time_limit=TIME_LIMIT)
predictor_custom.leaderboard(full)[["model", "score_test", "score_val", "fit_time_marginal"]].round(3)

# %% [markdown]
# ### 4.2. Подбор гиперпараметров (HPO)
#
# Вместо значения гиперпараметра передаём пространство (`space.Categorical`, `space.Int`, `space.Real`) и
# `hyperparameter_tune_kwargs`: число попыток и стратегию поиска. Каждая попытка — отдельная модель в лидерборде.

# %%
hpo_hyperparameters = {
    "RecursiveTabular": {
        "lags": space.Categorical([1, 2, 3, 24], list(range(1, 25)), list(range(1, 25)) + [48, 72, 168]),
        "differences": space.Categorical([], [24]),
        "target_scaler": space.Categorical("standard", "mean_abs"),
    },
}
predictor_hpo = fit_and_score(
    "HPO RecursiveTabular",
    hyperparameters=hpo_hyperparameters,
    hyperparameter_tune_kwargs={"num_trials": 8, "searcher": "random", "scheduler": "local"},
    time_limit=TIME_LIMIT,
)
predictor_hpo.leaderboard(full)[["model", "score_test", "score_val", "fit_time_marginal"]].round(3)

# %% [markdown]
# ## 5. Валидация: одно окно или несколько
#
# По умолчанию модели сравниваются на одном окне — последних `H` точках train. Это шумная оценка: по ней выбираются
# модели и веса ансамбля. `num_val_windows=k` — бэктест на `k` окнах, сдвинутых на `val_step_size` (по умолчанию `H`);
# цена — в `k` раз больше обучений. `refit_every_n_windows` — как часто переобучать модели между окнами.

# %%
predictor_3w = fit_and_score(
    "medium_quality, 3 окна", presets="medium_quality", time_limit=TIME_LIMIT, excluded_model_types=FOUNDATION,
    num_val_windows=3,
)
pd.concat(
    {
        "1 окно": predictor.leaderboard(full).set_index("model")[["score_val", "score_test"]],
        "3 окна": predictor_3w.leaderboard(full).set_index("model")[["score_val", "score_test"]],
    },
    axis=1,
).round(3)

# %% [markdown]
# ## 6. Предобученные модели: Chronos-2
#
# Chronos-2 — трансформер, предобученный на большом корпусе рядов. Zero-shot режим: модель не обучается на наших
# данных, а прогнозирует по контексту каждого ряда. Дообучение (`fine_tune=True`) — несколько шагов градиента на
# наших рядах. Обоим режимам нужен GPU (в Colab — T4).
#
# - `autogluon/chronos-2` — 120M параметров, zero-shot;
# - `autogluon/chronos-2-small` — 28M параметров, дообучение.

# %%
if torch.cuda.is_available():
    predictor_chronos = fit_and_score(
        "Chronos-2",
        hyperparameters={
            "Chronos2": [
                {"model_path": "autogluon/chronos-2", "ag_args": {"name_suffix": "ZeroShot"}},
                {"model_path": "autogluon/chronos-2-small", "fine_tune": True, "ag_args": {"name_suffix": "SmallFineTuned"}},
            ]
        },
        time_limit=TIME_LIMIT,
    )
    display(predictor_chronos.leaderboard(full)[["model", "score_test", "score_val", "fit_time_marginal", "pred_time_test"]].round(3))
else:
    print("GPU не найден — раздел пропущен")

# %% [markdown]
# ## 7. Итоги

# %%
show_results().sort_values("MASE")

# %% [markdown]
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
# - `predictor.feature_importance(full)` — важность ковариат через перестановки;
# - `predictor.backtest_predictions(...)` — прогнозы на нескольких окнах бэктеста.
