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
    # !uv pip install -r pyproject.toml --group lightautoml --system -q
    os.kill(os.getpid(), 9)  # force runtime restart

# %% [markdown]
# # LightAutoML: прогноз как табличная задача
#
# | Вопрос | LightAutoML (`AutoTS`) |
# |---|---|
# | Пространство поиска | табличные модели (линейная, RandomForest, CatBoost); признаки — лаги, разности, календарь |
# | Валидация | K-fold по нарезанным окнам |
# | Стратегия поиска | ряд → таблица окон → `TabularAutoML`: обучение моделей, тюнинг при наличии времени, взвешенный блендинг |
# | Бюджет | `timeout` на весь `fit` (по умолчанию 3600 с) |
# | Результат | бленд моделей, прогноз сразу на весь горизонт |
#
# Две особенности подхода:
#
# - **multi-output**: если горизонт больше одной точки, одна модель предсказывает сразу весь вектор значений;
# - **глобальная модель**: при нескольких рядах одна модель обучается на всех рядах сразу.
#
# В ноутбуке: обучение на одном ряде и на нескольких рядах, настройка признаков для рядов.

# %% [markdown]
# ## 0. Подготовка

# %%
# Стандартные библиотеки
import os
import requests

# Сторонние библиотеки
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error

# LightAutoML
from lightautoml.tasks import Task
from lightautoml.addons.autots.base import AutoTS
from lightautoml.dataset.roles import DatetimeRole
from lightautoml.automl.base import AutoML
from lightautoml.ml_algo.boost_cb import BoostCB
from lightautoml.ml_algo.linear_sklearn import LinearLBFGS
from lightautoml.pipelines.features.lgb_pipeline import LGBSeqSimpleFeatures
from lightautoml.pipelines.features.linear_pipeline import LinearTrendFeatures
from lightautoml.pipelines.ml.base import MLPipeline
from lightautoml.reader.base import DictToPandasSeqReader
from lightautoml.automl.blend import WeightedBlender
from lightautoml.ml_algo.random_forest import RandomForestSklearn

# Отключаем предупреждения
import warnings
warnings.filterwarnings("ignore")

# %% [markdown]
# Константы:
# - `HORIZON` — горизонт прогноза;
# - `TARGET_COLUMN`, `DATE_COLUMN`, `ID_COLUMN` — колонки с целевой переменной, датой и идентификатором ряда.

# %%
HORIZON = 30
TARGET_COLUMN = "value"
DATE_COLUMN = "date"
ID_COLUMN = "ID"


# %%
def draw_raw_ts(
    data: pd.DataFrame,
    id_column: str,
    target_column: str,
    date_column: str,
    ncols: int = 2,
):
    """Рисует все ряды из data на сетке графиков.
    Args:
        - data: pd.DataFrame с рядами
        - id_column: колонка с идентификатором ряда
        - target_column: колонка с целевой переменной
        - date_column: колонка с датой
        - ncols: число столбцов сетки
    """
    # Размер сетки
    num_ts = data[id_column].nunique()
    nrows = num_ts // ncols + num_ts % ncols
    fig, ax = plt.subplots(
        nrows,
        ncols,
        figsize=(24, 5 * nrows)
    )
    axes_to_del = nrows * ncols - num_ts
    for i in range(axes_to_del):
        i_row = (nrows - 1) - i // ncols
        i_col = (ncols - 1) - i % ncols
        fig.delaxes(ax[i_row][i_col])

    # Графики рядов
    for i, ts_id in enumerate(data[id_column].unique()):
        i_row = i // ncols
        i_col = i % ncols

        ts_df = data[data[id_column] == ts_id]
        ax = ax.reshape(nrows, ncols)
        ax[i_row, i_col].plot(ts_df[date_column], ts_df[target_column])
        ax[i_row, i_col].title.set_text(f"TS with ID {ts_id}")


# %% [markdown]
# ## 1. Данные

# %%
DATASET_DIR = '../data/'
DATASET_NAME = 'ts_data.csv'
DATASET_FULLNAME = os.path.join(DATASET_DIR, DATASET_NAME)
DATASET_URL = 'https://raw.githubusercontent.com/sb-ai-lab/LightAutoML/master/examples/data/ts_data.csv'
if not os.path.exists(DATASET_FULLNAME):
    os.makedirs(DATASET_DIR, exist_ok=True)
    dataset = requests.get(DATASET_URL).text
    with open(DATASET_FULLNAME, 'w') as output:
        output.write(dataset)

df = pd.read_csv(DATASET_FULLNAME)

# %%
df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN])
display(df.head())
print(f"data shape: {df.shape}")
print(f"number of time series in data: {df[ID_COLUMN].nunique()}")


# %% [markdown]
# Синтетические суточные ряды с трендом, сезонностью и событиями:

# %%
draw_raw_ts(df, ID_COLUMN, TARGET_COLUMN, DATE_COLUMN)

# %% [markdown]
# Holdout — последние `HORIZON = 30` точек каждого ряда.

# %%
# Assume, that our time series are aligned and have identical timestamps.
test_start = df[df[ID_COLUMN] == 0][DATE_COLUMN].values[-HORIZON]

train = df[df[DATE_COLUMN] < test_start].copy()
test = df[df[DATE_COLUMN] >= test_start].copy()

# %% [markdown]
# ## 2. Постановка задачи
#
# ### 2.1. Тип задачи
#
# `Task` задаёт тип задачи, функцию потерь и метрику. Прогноз на несколько точек вперёд — `"multi:reg"`
# (многомерная регрессия). LightGBM для `multi:reg` не поддерживается — об этом предупреждение ниже.

# %%
task = Task("multi:reg", greater_is_better=False, metric="mae", loss="mae")

# %% [markdown]
# ### 2.2. Роли колонок
#
# Обязательна только роль `"target"`. Если рядов несколько, нужна роль `"id"` — по ней наблюдения группируются
# в ряды. Календарные признаки задаются через `DatetimeRole(seasonality=...)`: доступны `y`, `m`, `d`, `wd`,
# `hour`, `min`, `sec`, `ms`, `ns`.

# %%
univariate_roles = {
    "target": TARGET_COLUMN,
    DatetimeRole(seasonality=('d', 'm', 'wd'), base_date=True): DATE_COLUMN,
}

global_modelling_roles = {
    "target": TARGET_COLUMN,
    DatetimeRole(seasonality=('d', 'm', 'wd'), base_date=True): DATE_COLUMN,
    "id": ID_COLUMN
}

# %% [markdown]
# ### 2.3. Как ряд превращается в таблицу
#
# Параметры `AutoTS`:
# - `task` — тип задачи;
# - `seq_params` — нарезка ряда на окна (параметры reader'а):
#   - `case` — тип задачи (`next_values` — прогноз следующих значений);
#   - `n_target` — горизонт прогноза;
#   - `history` — длина истории, из которой строятся признаки: для $y_t$ — значения $y_{t-history}, \dots, y_{t-1}$;
#   - `step` — шаг между соседними окнами в обучающей выборке (больше шаг — меньше строк);
#   - `test_last` — тестовое окно строится от последней точки обучающей выборки;
#   - `from_last` — обучающие окна отсчитываются от последней возможной точки;
# - `transformers_params` (передаётся как `time_series_pipeline_params`) — признаки по окну:
#   - `lag_features` — лаги целевой и остальных не-временных колонок;
#   - `lag_time_features` — лаги календарных признаков;
#   - `diff_features` — разности с заданными лагами;
# - `time_series_trend_params` — отдельная модель тренда: ряд детрендируется до основного `TabularAutoML`.
#
# Значения в `transformers_params`: `True` — значения по умолчанию (`lag_features=30`, `lag_time_features=30`,
# `diff_features=7`); `int` — все лаги от 1 до заданного; список — только указанные лаги.
#
# Постановка: по известным значениям в моменты $T_{-N+1}, \dots, T_0$ предсказать значения в $T_1, \dots, T_F$.
#
# <img src="https://raw.githubusercontent.com/sb-ai-lab/LightAutoML/master/imgs/tutorial_11_general_problem_statement.png" alt="Постановка задачи"/>
#
# Пример при $N = 10$, $F = 3$: индексы train и test в ряде.
#
# <img src="https://raw.githubusercontent.com/sb-ai-lab/LightAutoML/master/imgs/tutorial_11_case_problem_statement.png" alt="Пример постановки"/>
#
# Как `history` и `step` нарезают ряд на обучающие окна (синие — история, оранжевые — цель; нижняя строка —
# тестовое окно):
#
# <img src="https://raw.githubusercontent.com/sb-ai-lab/LightAutoML/master/imgs/tutorial_11_history_step_params.png" alt="Параметры history и step"/>
#
# Как из окон строится таблица признаков (`history=5`, `step=1`): лаги временных признаков, лаги ряда, разности
# и целевой вектор из `n_target` значений.
#
# <img src="https://raw.githubusercontent.com/sb-ai-lab/LightAutoML/master/imgs/tutorial_11_transformers_params.png" alt="Построение признаков"/>

# %%
seq_params = {
    "seq0": {
        "case": "next_values",
        "params": {
            "n_target": HORIZON,
            "history": HORIZON,
            "step": 1,
            "from_last": True,
            "test_last": True
        }
    }
}

transformers_params = {
    "lag_features": 30,
    "lag_time_features": 30,
    "diff_features": [1, 2, 3, 4, 5, 6, 7, 14],
}

# You can try specify parameters for trend model too
# trend_params = {
#     'trend': False,
#     'train_on_trend': False,
#     'trend_type': 'decompose',  # one of 'decompose', 'decompose_STL', 'linear' or 'rolling'
#     'trend_size': 1,
#     'decompose_period': 30,
#     'detect_step_quantile': 0.01,
#     'detect_step_window': 1,
#     'detect_step_threshold': 0.7,
#     'rolling_size': 1,
#     'verbose': 0
# }

automl = AutoTS(
    task,
    reader_params = {
        "seq_params": seq_params
    },
    time_series_trend_params={
        "trend": False,
    },
    time_series_pipeline_params=transformers_params
)

# %% [markdown]
# `reader_params`, `time_series_trend_params`, `time_series_pipeline_params`, `general_params` — ключи
# YAML-конфига пресета `TabularAutoML` (`lightautoml/automl/presets/time_series_config.yml`, с комментариями
# к каждому ключу). Любой ключ можно переопределить своим `.yml` или аргументом `AutoTS`, как в ячейке выше.

# %% [markdown]
# ## 3. Обучение
#
# ### 3.1. Локальная модель: один ряд

# %%
# leave only ts with ID = 4
ID = 4

univariate_train = train[train[ID_COLUMN] == ID].drop("ID", axis=1)
univariate_test = test[test[ID_COLUMN] == ID].drop("ID", axis=1)

# %%
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

# %% [markdown]
# `verbose=4` — подробный лог: какие модели обучаются, скор на фолдах, блендинг и итоговый состав модели.

# %%
univariate_train_pred, _ = automl.fit_predict(univariate_train, univariate_roles, verbose=4)
univariate_forecast, _ = automl.predict(univariate_train)

# %% [markdown]
# Прогноз и MAE на holdout:

# %%
print(univariate_forecast, "\n")
print(f"MAE: {mean_absolute_error(univariate_test.value, univariate_forecast)}")

# %%
last_N = min(len(train), 100)

fig = plt.figure(figsize=(13, 5))
plt.plot(
    univariate_train[DATE_COLUMN][-last_N:],
    univariate_train[TARGET_COLUMN][-last_N:],
    c="#003865",
    label="train"
)
plt.plot(
    univariate_test[DATE_COLUMN],
    univariate_test[TARGET_COLUMN],
    c="#EF5B0C",
    label="test",
    marker="o",
    markersize=4
)
plt.plot(
    univariate_test[DATE_COLUMN],
    univariate_forecast,
    c="#3CCF4E",
    label="forecast",
    marker="o",
    markersize=4
)

plt.xlabel("Date")
plt.ylabel("Value")
plt.title(f"Train, test and forecasts of LightAutoML (univariate) for TS with ID {ID}")
plt.legend()
plt.show()

# %% [markdown]
# Локальные модели для всех рядов: отдельный `fit_predict` на каждый ряд, прогнозы собираем в одну таблицу.

# %%
ID_array = np.repeat(df[ID_COLUMN].unique(), HORIZON)
test_array = np.array([])
pred_array = np.array([])
date_array = np.array([]).astype("datetime64")

for ts_id in df[ID_COLUMN].unique():
    univariate_train = train[train[ID_COLUMN] == ts_id]
    univariate_test = test[test[ID_COLUMN] == ts_id]

    # Model fit_predict
    _, _ = automl.fit_predict(univariate_train, univariate_roles)
    univariate_forecast, _ = automl.predict(univariate_train)
    pred_array = np.append(pred_array, univariate_forecast)
    test_array = np.append(test_array, univariate_test[TARGET_COLUMN].values)
    date_array = np.append(date_array, univariate_test[DATE_COLUMN].values)

# Collect results
res_df_dict = {
    "ID": ID_array,
    "pred": pred_array,
    "date": date_array,
    "test": test_array
}

res_df_univariate = pd.DataFrame(res_df_dict)

# %%
res_df_univariate.head()

# %% [markdown]
# MAE по рядам:

# %%
mae_df_univariate = res_df_univariate.groupby("ID").apply(
    lambda x: mean_absolute_error(x["test"], x["pred"])
).reset_index()

mae_df_univariate.columns = ["ID", "MAE_univariate"]
mae_df_univariate

# %% [markdown]
# ### 3.2. Глобальная модель: все ряды сразу
#
# Колонка с ролью `"id"` используется для группировки наблюдений в ряды. Её копия `id_2` передаётся без явной
# роли, как обычная колонка таблицы, — по рекомендации авторов библиотеки для лучшей генерации признаков.

# %%
# Duplicate ID column for better feature generating
train["id_2"] = train[ID_COLUMN]

# %%
oof_pred_seq = automl.fit_predict(train, roles=global_modelling_roles, verbose=4)
seq_test = automl.predict(train, return_raw=True)

# %% [markdown]
# `predict(..., return_raw=True)` возвращает объект с полями:
# - `seq_test.date` — дата, от которой строится прогноз;
# - `seq_test.id` — идентификаторы рядов;
# - `seq_test.data` — прогнозы, массив (число рядов × `HORIZON`).
#
# Собираем их в таблицу и присоединяем факт:

# %%
freq = pd.infer_freq(train[DATE_COLUMN].iloc[:10])
date_list = [seq_test.date[0] + pd.Timedelta(1+i, unit=freq) for i in range(HORIZON)]
date_list = date_list * len(seq_test.id)
pred_list = list(seq_test.data.reshape(-1))
id_list = np.repeat(seq_test.id, HORIZON)

df_dict = {
    "ID": id_list,
    "date": date_list,
    "pred": pred_list
}

res_df_global = pd.DataFrame(df_dict)
res_df_global = res_df_global.merge(test, on=["ID", "date"])

res_df_global

# %% [markdown]
# MAE по рядам:

# %%
mae_df_global = res_df_global.groupby("ID").apply(
    lambda x: mean_absolute_error(x["value"], x["pred"])
).reset_index()

mae_df_global.columns = ["ID", "MAE_global"]
mae_df_global

# %% [markdown]
# ## 4. Сравнение: локальные модели vs глобальная

# %%
mae_df_global.merge(mae_df_univariate, on=["ID"])

# %%
LAST_TRAIN_N = 120

num_ids = len(df[ID_COLUMN].value_counts())
subplots_num_columns = 2
subplots_num_rows = num_ids // 2 + num_ids % 2
fig, ax = plt.subplots(
    subplots_num_rows,
    subplots_num_columns,
    figsize=(24, 5 * subplots_num_rows)
)

for i, ts_id in enumerate(df[ID_COLUMN].unique()):
    i_row = i // 2
    i_col = i % 2

    current_train = train[train[ID_COLUMN] == ts_id]
    current_res_df_univariate = res_df_univariate[res_df_univariate[ID_COLUMN] == ts_id]
    current_res_df_global = res_df_global[res_df_global[ID_COLUMN] == ts_id]

    ax[i_row, i_col].plot(current_train[DATE_COLUMN][-LAST_TRAIN_N:], current_train[TARGET_COLUMN][-LAST_TRAIN_N:], c='b', label='train')
    ax[i_row, i_col].plot(current_res_df_univariate[DATE_COLUMN], current_res_df_univariate["test"], c='g', label='test')
    ax[i_row, i_col].plot(current_res_df_univariate[DATE_COLUMN], current_res_df_univariate["pred"], c='r', label='pred univariate')
    ax[i_row, i_col].plot(current_res_df_global[DATE_COLUMN], current_res_df_global["pred"], c='indigo', label='pred global')

    ax[i_row, i_col].title.set_text(f"TS with ID {ts_id}")
    ax[i_row, i_col].legend()

axes_to_del = i_row * subplots_num_rows + i_col * subplots_num_columns - num_ids
for i in range(axes_to_del):
    i_row = (subplots_num_rows - 1) - i // 2
    i_col = (subplots_num_columns - 1) - i % 2
    fig.delaxes(ax[i_row][i_col])

plt.show();

# %% [markdown]
# ## 5. Итоги
#
# - LightAutoML решает прогноз как табличную задачу: окна → multi-output регрессия → бленд табличных моделей.
#   Всё, что относится к рядам (нарезка, признаки, тренд), задаётся конфигом; остальное делает `TabularAutoML`.
# - Глобальная модель на всех рядах дала меньшую MAE, чем локальные, на 4 рядах из 5.
# - В запусках с подробным логом (ряд 4 и глобальная модель) бленд оставил только CatBoost с весом 1 — см.
#   описание модели в конце лога.
# - Главные рычаги — `history`, `step` и набор признаков окна; `timeout` ограничивает время всего `fit`.

# %% [markdown]
# ## Для самостоятельного изучения
#
# - модель тренда: `time_series_trend_params={"trend": True, "trend_type": "decompose" | "decompose_STL" | "linear" | "rolling", ...}`
#   (полный набор параметров — в закомментированном `trend_params` выше);
# - `general_params={"use_algos": [["cb"]]}` — ограничить набор моделей;
# - экзогенные признаки — дополнительные колонки той же таблицы с ролями (`"numeric"`, `"category"`), их лаги
#   задаются `lag_features`;
# - [документация LightAutoML](https://lightautoml.readthedocs.io/en/latest).
