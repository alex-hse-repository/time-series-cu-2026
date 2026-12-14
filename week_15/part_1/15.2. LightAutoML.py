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
    # !uv pip install -r pyproject.toml --group lightautoml --system -q
    os.kill(os.getpid(), 9)  # force runtime restart

# %% [markdown]
# # LightAutoML: прогноз как табличная задача
#
# | Вопрос | LightAutoML (`AutoTS`) |
# |---|---|
# | Пространство поиска | табличные модели: линейная (L2), RandomForest, CatBoost; признаки — лаги, разности, календарь |
# | Валидация | K-fold по нарезанным окнам (по умолчанию `cv=2`) |
# | Стратегия поиска | ряд → таблица окон → `TabularAutoML`: обучение моделей, тюнинг гиперпараметров (Optuna) при наличии времени, взвешенный блендинг |
# | Бюджет | `timeout` на весь `fit` |
# | Результат | бленд моделей, прогноз сразу на весь горизонт |
#
# Две особенности подхода:
#
# - **multi-output**: одна модель предсказывает сразу вектор из `H` значений (а не шаг за шагом);
# - **глобальная модель**: все ряды нарезаются на окна и складываются в одну таблицу.

# %%
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightautoml.addons.autots.base import AutoTS
from lightautoml.dataset.roles import DatetimeRole
from lightautoml.tasks import Task

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})

# %% [markdown]
# ## 1. Данные
#
# 200 почасовых рядов из M4 Hourly, горизонт — 48 часов; последние 48 точек каждого ряда — holdout.
# LightAutoML принимает обычную long-таблицу `item_id, timestamp, target`.

# %%
H = 48
TIMEOUT = 300  # секунд на один fit

df = pd.read_csv("https://autogluon.s3.amazonaws.com/datasets/timeseries/m4_hourly_subset/test.csv", parse_dates=["timestamp"])
test = df.groupby("item_id").tail(H)
train = df.drop(test.index)
y_test = test.assign(h=test.groupby("item_id").cumcount()).pivot(index="item_id", columns="h", values="target")

print(f"рядов: {df.item_id.nunique()}, train: {len(train)} строк")
train.head()

# %% [markdown]
# ## 2. Метрика и планка
#
# MASE с сезонностью 24: MAE прогноза, нормированная на MAE суточного наивного прогноза внутри train.
# Планка — сезонный наивный прогноз (последние сутки train, повторённые дважды).

# %%
naive_scale = train.groupby("item_id")["target"].apply(lambda s: s.diff(24).abs().mean())
results = {}


def mase(pred):
    """pred: DataFrame item_id × шаг горизонта → средняя MASE по рядам."""
    mae = (pred.loc[y_test.index].to_numpy() - y_test.to_numpy()).__abs__().mean(axis=1)
    return (mae / naive_scale.loc[y_test.index].to_numpy()).mean()


last_day = train.groupby("item_id").tail(24).assign(h=lambda d: d.groupby("item_id").cumcount())
naive = last_day.pivot(index="item_id", columns="h", values="target")
naive = pd.concat([naive, naive], axis=1).set_axis(range(H), axis=1)
results["сезонный наивный"] = {"MASE": mase(naive), "время fit, с": 0.0}
pd.DataFrame(results).T

# %% [markdown]
# ## 3. Как ряд превращается в таблицу
#
# `AutoTS` настраивается тремя группами параметров:
#
# - `seq_params` — нарезка окон: `history` точек истории → `n_target` точек целевого вектора, окна берутся через
#   `step` точек;
# - `time_series_pipeline_params` — признаки по окну: `lag_features` (последние значения), `diff_features`
#   (разности), `lag_time_features` (лаги календарных признаков);
# - `time_series_trend_params` — отдельная модель тренда: ряд детрендируется, основная модель учит остаток.
#
# Роли колонок: `target`, `id` (для глобальной модели), `DatetimeRole` с набором календарных признаков.
#
# Обёртка ниже обучает `AutoTS` на long-таблице и возвращает прогноз в виде `item_id × шаг горизонта`.

# %%
task = Task("multi:reg", greater_is_better=False, metric="mae", loss="mae")
roles = {
    "target": "target",
    "id": "item_id",
    DatetimeRole(seasonality=("hour", "wd"), base_date=True): "timestamp",
}


def fit_autots(name, data, history=48, step=1, pipeline_params=None, trend=False, **kwargs):
    """Обучает AutoTS на data и возвращает (модель, прогноз item_id × шаг)."""
    automl = AutoTS(
        task,
        reader_params={
            "seq_params": {
                "seq0": {
                    "case": "next_values",
                    "params": {"n_target": H, "history": history, "step": step, "from_last": True, "test_last": True},
                }
            }
        },
        time_series_trend_params={"trend": trend},
        time_series_pipeline_params=pipeline_params or {"lag_features": 48, "lag_time_features": 10, "diff_features": [1, 24]},
        timeout=TIMEOUT,
        **kwargs,
    )
    start = time.perf_counter()
    automl.fit_predict(data, roles, verbose=0)
    seconds = time.perf_counter() - start
    raw = automl.predict(data, return_raw=True)  # raw.data: (n_series, H), raw.id: id рядов
    pred = pd.DataFrame(raw.data, index=raw.id)
    results[name] = {"время fit, с": seconds}
    return automl, pred


# %% [markdown]
# ## 4. Запуск на исходных рядах

# %%
automl_raw, pred_raw = fit_autots("исходные ряды", train)
results["исходные ряды"]["MASE"] = mase(pred_raw)
pd.DataFrame(results).T.round(3)

# %% [markdown]
# Глобальная модель учится на сырых значениях, а уровни рядов отличаются на порядки:

# %%
train.groupby("item_id")["target"].mean().describe().round(0)

# %% [markdown]
# Ошибка MAE в целевой функции определяется крупными рядами, а признаки-лаги мелких рядов лежат в другой
# области значений, чем у крупных. В отличие от многих библиотек для рядов, LightAutoML не масштабирует ряды
# сам — это нужно сделать до `fit`.

# %% [markdown]
# ## 5. Нормировка рядов
#
# Делим каждый ряд на его среднее по train, после прогноза умножаем обратно.

# %%
level = train.groupby("item_id")["target"].mean()
train_scaled = train.assign(target=train["target"] / train["item_id"].map(level))

automl, pred_scaled = fit_autots("нормированные ряды", train_scaled)
pred_scaled = pred_scaled.mul(level, axis=0)
results["нормированные ряды"]["MASE"] = mase(pred_scaled)
pd.DataFrame(results).T.round(3)

# %%
fig, axes = plt.subplots(2, 2, figsize=(14, 6))
for ax, item in zip(axes.flat, y_test.index[::50]):
    hist = train[train.item_id == item].tail(5 * 24)
    ax.plot(hist.timestamp, hist.target, color="black", lw=1, label="история")
    future = test[test.item_id == item].timestamp
    ax.plot(future, y_test.loc[item], color="black", lw=1, ls="--", label="факт")
    ax.plot(future, pred_scaled.loc[item], color="tab:red", lw=1.5, label="прогноз")
    ax.set_title(item)
    ax.tick_params(axis="x", labelrotation=30)
axes[0, 0].legend()
plt.tight_layout()

# %% [markdown]
# ## 6. Что нашёл поиск
#
# `automl.automl_seq` — обычный `TabularAutoML`. Его состав: какие модели обучены и с какими весами вошли в бленд.

# %%
print(automl.automl_seq.create_model_str_desc())

# %% [markdown]
# `N averaged models` — модели, обученные на фолдах кросс-валидации (`cv` в `reader_params`): их прогнозы
# усредняются. Коэффициенты перед моделями — веса бленда; модели с нулевым весом в описание не попадают.
#
# Для `multi:reg` LightGBM и XGBoost в LightAutoML не поддерживаются (предупреждение при создании модели), поэтому
# в пространстве поиска остаются линейная модель, RandomForest и CatBoost.
#
# ## 7. Управляем поиском
#
# Основные рычаги — представление ряда в таблице (`history`, `step`, признаки) и набор алгоритмов
# (`general_params={"use_algos": ...}`).
#
# **Длиннее история + недельный лаг.** Окно в неделю (168 часов) и разности с лагом 1, 24 и 168.

# %%
_, pred = fit_autots(
    "история 168, разности 1/24/168",
    train_scaled,
    history=168,
    pipeline_params={"lag_features": 168, "lag_time_features": 10, "diff_features": [1, 24, 168]},
)
results["история 168, разности 1/24/168"]["MASE"] = mase(pred.mul(level, axis=0))

# %% [markdown]
# **Реже нарезка.** `step=24` — одно окно в сутки: таблица в 24 раза меньше, обучение быстрее.

# %%
_, pred = fit_autots("step=24", train_scaled, step=24)
results["step=24"]["MASE"] = mase(pred.mul(level, axis=0))

# %% [markdown]
# **Только CatBoost** вместо набора моделей по умолчанию.

# %%
_, pred = fit_autots("только CatBoost", train_scaled, general_params={"use_algos": [["cb"]]})
results["только CatBoost"]["MASE"] = mase(pred.mul(level, axis=0))

# %% [markdown]
# ## 8. Итоги

# %%
pd.DataFrame(results).T[["MASE", "время fit, с"]].astype(float).round(3).sort_values("MASE")

# %% [markdown]
# - LightAutoML решает прогноз как табличную задачу: окна → multi-output регрессия → бленд табличных моделей.
#   Всё, что касается рядов (нарезка, признаки, тренд), задаётся конфигом, остальное делает `TabularAutoML`.
# - Масштабирование рядов — на стороне пользователя: без него глобальная модель на рядах разного уровня работает
#   хуже наивного прогноза.
# - Главные рычаги качества и времени — длина истории, шаг нарезки и признаки окна; `timeout` — ориентир, а не жёсткий
#   лимит.

# %% [markdown]
# ## Для самостоятельного изучения
#
# - модель тренда: `time_series_trend_params={"trend": True, "trend_type": "decompose" | "decompose_STL" | "linear" | "rolling", ...}`;
# - полный конфиг пресета — `lightautoml/automl/presets/time_series_config.yml`, любой ключ можно переопределить
#   аргументом `AutoTS`;
# - экзогенные признаки — дополнительные колонки той же таблицы с ролями (`"numeric"`, `"category"`); их лаги задаются
#   `lag_features`.
