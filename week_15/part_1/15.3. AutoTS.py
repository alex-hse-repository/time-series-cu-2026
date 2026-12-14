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
#     display_name: '[810] 12CPU-128GB-1xa100 Python 3 (ipykernel)'
#     language: python
#     name: 810b34a9-7f9c-453f-85bf-922a0fec0993-1676128018/python3
# ---

# %%
import os
import sys

# Проверяем, запущен ли ноутбук в среде Google Colab
if "google.colab" in sys.modules:
    # !pip install uv -q
    # !wget https://raw.githubusercontent.com/alex-hse-repository/time-series-cu-2026/refs/heads/main/week_15/pyproject.toml -q
    # !uv pip install -r pyproject.toml --group autots --system -q
    os.kill(os.getpid(), 9)  # force runtime restart

# %% [markdown]
# # AutoTS: генетический поиск по шаблонам
#
# | Вопрос | AutoTS |
# |---|---|
# | Пространство поиска | **шаблон** = модель (наивные, ETS, ARIMA, регрессии, motif-модели, ...) + цепочка преобразований (детренд, сглаживание, масштабирование, ...) + их параметры |
# | Валидация | несколько окон бэктеста (`num_validations`, `validation_method`) |
# | Стратегия поиска | генетический алгоритм: случайные шаблоны → лучшие скрещиваются и мутируют → следующее поколение; лучшие кандидаты дополнительно проверяются на всех окнах |
# | Бюджет | `max_generations`, `model_list`, `transformer_list` |
# | Результат | лучший шаблон или ансамбль, таблица всех кандидатов, шаблон можно сохранить и переиспользовать |
#
# Отличие от табличного AutoML: перебираются не только модели, но и способы предобработки ряда. Отбор
# идёт по взвешенной сумме нескольких метрик.

# %% cell_uid="c1d4f3b8" last_seq_id=75 kernel_session_id="989229d1-c88a8c0ecf6703d5152b8ed0" cleared_seq_id=0 cleared_kernel_session_id="" last_execution_id="7d342bd8-4023-4016-8e06-4edcd25d0472"
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from autots import AutoTS
from autots.models.model_list import model_lists

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})

# %% [markdown]
# ## 1. Данные
#
# 200 почасовых рядов из M4 Hourly, горизонт — 48 часов; последние 48 точек каждого ряда — holdout.
#
# AutoTS работает с широкой таблицей «время × ряд» и прогнозирует от общей последней даты. Ряды M4 разной длины
# и заканчиваются в разные моменты, а метки времени в M4 синтетические. Поэтому выравниваем ряды по концу: берём
# последние `L = 700` точек train каждого ряда на общей часовой оси.

# %% cell_uid="f2fee8b9" last_seq_id=81 kernel_session_id="989229d1-c88a8c0ecf6703d5152b8ed0" cleared_seq_id=0 cleared_kernel_session_id="" last_execution_id="d1aaeb33-02c8-4003-82bf-9ff15ccf8598"
H = 48
L = 700
GENERATIONS = 10  # поколений генетического поиска на один fit

df = pd.read_csv("https://autogluon.s3.amazonaws.com/datasets/timeseries/m4_hourly_subset/test.csv")
test = df.groupby("item_id").tail(H)
train = df.drop(test.index)

index = pd.date_range("2000-01-01", periods=L + H, freq="h")
wide = pd.DataFrame({item: g["target"].to_numpy()[-L:] for item, g in train.groupby("item_id")}, index=index[:L])
y_test = pd.DataFrame({item: g["target"].to_numpy() for item, g in test.groupby("item_id")}, index=index[L:])
print(wide.shape)
wide.iloc[:5, :5]

# %% [markdown]
# ## 2. Метрика и планка
#
# MASE с сезонностью 24, масштаб — MAE суточного наивного прогноза по всему train. Планка — сезонный наивный
# прогноз (последние сутки train, повторённые дважды).

# %% cell_uid="1ccf765d" last_seq_id=86 kernel_session_id="989229d1-c88a8c0ecf6703d5152b8ed0" cleared_seq_id=0 cleared_kernel_session_id="" last_execution_id="fc01570f-db06-4bb4-987b-45ef4d9202dc"
naive_scale = train.groupby("item_id")["target"].apply(lambda s: s.diff(24).abs().mean())
results = {}


def mase(forecast):
    """forecast: DataFrame время × ряд на горизонте H → средняя MASE по рядам."""
    return ((forecast - y_test).abs().mean() / naive_scale).mean()


naive = pd.concat([wide.tail(24)] * 2).set_axis(y_test.index)
results["сезонный наивный"] = {"MASE": mase(naive), "время fit, с": 0.0, "лучшая модель": "SeasonalNaive"}
pd.DataFrame(results).T

# %% [markdown]
# ## 3. Пространство поиска
#
# Модели задаются списком или именем готового набора:

# %% cell_uid="3840c649" last_seq_id=91 kernel_session_id="989229d1-c88a8c0ecf6703d5152b8ed0" cleared_seq_id=0 cleared_kernel_session_id="" last_execution_id="94f0f4d5-4589-4766-8c45-3b08e5378d65"
{name: len(models) for name, models in model_lists.items() if name in ["superfast", "fast", "default", "all"]}

# %% cell_uid="c83b81c1" last_seq_id=96 kernel_session_id="989229d1-c88a8c0ecf6703d5152b8ed0" cleared_seq_id=0 cleared_kernel_session_id="" last_execution_id="300fad6f-7e41-47a2-9ab5-8a7192c73ae7"
model_lists["superfast"]

# %% [markdown]
# Преобразования — так же, именем набора (`"superfast"`, `"fast"`, `"all"`, ...) или списком. Шаблон может содержать
# цепочку до `transformer_max_depth` преобразований.
#
# Все запуски ниже — через одну функцию.
#
# Случайно сгенерированные шаблоны иногда несовместимы с данными (например, `regression_type="User"` без
# `future_regressor` или преобразование, которое не обращается). Такой кандидат падает, AutoTS печатает
# `Template Eval Error`, записывает ему худший скор и продолжает поиск.

# %% cell_uid="e4a00da1" last_seq_id=266 kernel_session_id="989229d1-c88a8c0ecf6703d5152b8ed0" cleared_seq_id=0 cleared_kernel_session_id="" last_execution_id="d91d71b7-2962-4145-bf7e-3c8e916e6a03"
def fit_autots(name, **kwargs):
    params = dict(
        forecast_length=H,
        frequency="h",
        model_list="superfast",
        transformer_list="superfast",
        max_generations=GENERATIONS,
        num_validations=2,
        validation_method="backwards",
        ensemble=None,
        random_seed=0,
        n_jobs="auto",
        verbose=0,
    )
    params.update(kwargs)
    model = AutoTS(**params)
    start = time.perf_counter()
    model.fit(wide)
    seconds = time.perf_counter() - start
    forecast = model.predict().forecast
    results[name] = {"MASE": mase(forecast), "время fit, с": seconds, "лучшая модель": model.best_model_name}
    return model, forecast


# %% [markdown]
# ## 4. Запуск с метриками по умолчанию
#
# По умолчанию шаблоны сравниваются по взвешенной сумме метрик (`metric_weighting`): sMAPE (вес 5), MAE и RMSE
# (по 2), SPL — качество интервалов (3), и ещё несколько с малыми весами, включая время работы.

# %% cell_uid="dafa0fab" last_seq_id=325 kernel_session_id="989229d1-c88a8c0ecf6703d5152b8ed0" cleared_seq_id=0 cleared_kernel_session_id="" last_execution_id="c0ba2b63-33f7-453b-8d1d-eb98ae423a7c"
model_default, _ = fit_autots("метрики по умолчанию")
pd.DataFrame(results).T

# %% [markdown]
# ## 5. Своя метрика отбора
#
# AutoTS выбирает то, что оптимизирует его метрика. `custom_metric(A, F, df_train, prediction_interval)` возвращает
# ошибку по каждому ряду (`A` — факт, `F` — прогноз на окне валидации, `df_train` — история до окна), её вес —
# `custom_weighting`. Оставляем только MASE.

# %% cell_uid="f1d58e06" last_seq_id=499 kernel_session_id="989229d1-c88a8c0ecf6703d5152b8ed0" cleared_seq_id=0 cleared_kernel_session_id="" last_execution_id="975d21f2-f110-4024-9153-2f3e2cf03078"
def mase_metric(A, F, df_train, prediction_interval):
    scale = np.nanmean(np.abs(df_train[24:] - df_train[:-24]), axis=0)
    return np.nanmean(np.abs(A - F), axis=0) / scale


MASE_ONLY = {"metric_weighting": {"custom_weighting": 1}, "custom_metric": mase_metric}

model, forecast = fit_autots("MASE как метрика отбора", **MASE_ONLY)
pd.DataFrame(results).T

# %% [markdown]
# ## 6. Что нашёл поиск
#
# `results()` — все проверенные шаблоны: модель, параметры, преобразования, метрики, время. `Score` — итоговая
# взвешенная метрика (меньше — лучше).

# %% cell_uid="f17de580" last_seq_id=504 kernel_session_id="989229d1-c88a8c0ecf6703d5152b8ed0" cleared_seq_id=0 cleared_kernel_session_id="" last_execution_id="bbd672d5-064e-49f2-b011-3e79ed8e7845"
candidates = model.results()
candidates.sort_values("Score")[["Model", "Generation", "custom", "Score", "TotalRuntime"]].head(10)

# %% [markdown]
# Победивший шаблон: модель, её параметры и цепочка преобразований.

# %% cell_uid="f20611c9" last_seq_id=509 kernel_session_id="989229d1-c88a8c0ecf6703d5152b8ed0" cleared_seq_id=0 cleared_kernel_session_id="" last_execution_id="eb1fc0d5-f50c-42e0-b23f-1cd5643c438f"
print(model.best_model_name)
print(model.best_model_params)
print(model.best_model_transformation_params)

# %% [markdown]
# Как улучшается лучший скор от поколения к поколению:

# %% cell_uid="fbe2e82d" last_seq_id=514 kernel_session_id="989229d1-c88a8c0ecf6703d5152b8ed0" cleared_seq_id=0 cleared_kernel_session_id="" last_execution_id="abe510b0-e276-4bf8-a62e-ce766713f333"
model.plot_generation_loss();

# %% [markdown]
# Какие типы моделей чаще всего проверялись (генетика тратит больше попыток на успешные классы моделей):

# %% cell_uid="5c9e80e8" last_seq_id=519 kernel_session_id="989229d1-c88a8c0ecf6703d5152b8ed0" cleared_seq_id=0 cleared_kernel_session_id="" last_execution_id="6d99dbb1-6855-4e49-a1ef-e7983ed90f2c"
candidates["Model"].value_counts().head(10)

# %% [markdown]
# ## 7. Horizontal ensemble: своя модель для каждого ряда
#
# `ensemble="horizontal-max"` — после поиска для каждого ряда выбирается лучший по валидации шаблон из найденных.
# Это противоположность глобальной модели: ряды не делят одну модель, каждый получает свою.
#
# Выбор по рядам считается только по встроенным метрикам, `custom_metric` в нём не участвует: с одним
# `custom_weighting` у всех кандидатов скор ряда равен нулю, и всем рядам достаётся один шаблон. Поэтому
# добавляем `mae_weighting` — внутри одного ряда MAE ранжирует кандидатов так же, как MASE.

# %% cell_uid="342d547f" last_seq_id=556 kernel_session_id="989229d1-c88a8c0ecf6703d5152b8ed0" cleared_seq_id=0 cleared_kernel_session_id="" last_execution_id="d0cae52e-eb91-450c-9137-4533c76e0ac0"
model_horizontal, forecast_horizontal = fit_autots(
    "horizontal ensemble",
    ensemble="horizontal-max",
    metric_weighting={"custom_weighting": 1, "mae_weighting": 1},
    custom_metric=mase_metric,
)
pd.DataFrame(results).T

# %% cell_uid="9a0f093b" last_seq_id=561 kernel_session_id="989229d1-c88a8c0ecf6703d5152b8ed0" cleared_seq_id=0 cleared_kernel_session_id="" last_execution_id="3ea327c2-0480-42c5-918e-f67a50a83900"
per_series = model_horizontal.horizontal_to_df()
per_series["Model"].value_counts()

# %% cell_uid="979a671d" last_seq_id=566 kernel_session_id="989229d1-c88a8c0ecf6703d5152b8ed0" cleared_seq_id=0 cleared_kernel_session_id="" last_execution_id="1bea4478-a94b-417b-b2ce-378e6720d577"
fig, axes = plt.subplots(2, 2, figsize=(14, 6))
chosen = per_series.set_index("Series")["Model"]
for ax, item in zip(axes.flat, wide.columns[::50]):
    ax.plot(wide[item].tail(5 * 24), color="black", lw=1, label="история")
    ax.plot(y_test[item], color="black", lw=1, ls="--", label="факт")
    ax.plot(forecast_horizontal[item], color="tab:red", lw=1.5, label="прогноз")
    ax.set_title(f"{item}: {chosen.get(item, '?')}")
    ax.tick_params(axis="x", labelrotation=30)
axes[0, 0].legend()
plt.tight_layout()

# %% [markdown]
# ## 8. Шаблоны: поиск один раз, применение много раз
#
# Найденные шаблоны сохраняются в csv. Новый `AutoTS` с `max_generations=0` импортирует их и только переобучает на
# свежих данных — без поиска.

# %% cell_uid="ac9a6482" last_seq_id=571 kernel_session_id="989229d1-c88a8c0ecf6703d5152b8ed0" cleared_seq_id=0 cleared_kernel_session_id="" last_execution_id="13c4add9-aaa5-452e-bb85-03bf5aaa35d7"
model.export_template("autots_template.csv", models="best", n=5, max_per_model_class=1)
pd.read_csv("autots_template.csv")[["Model", "ModelParameters"]]

# %% cell_uid="50c87cdb" last_seq_id=576 kernel_session_id="989229d1-c88a8c0ecf6703d5152b8ed0" cleared_seq_id=0 cleared_kernel_session_id="" last_execution_id="7c1c3bb7-e034-4bd9-929e-024d2fe6acba"
start = time.perf_counter()
reused = AutoTS(forecast_length=H, frequency="h", max_generations=0, num_validations=0, verbose=0, **MASE_ONLY)
reused = reused.import_template("autots_template.csv", method="only")
reused.fit(wide)
results["импорт шаблона, без поиска"] = {
    "MASE": mase(reused.predict().forecast),
    "время fit, с": time.perf_counter() - start,
    "лучшая модель": reused.best_model_name,
}
pd.DataFrame(results).T

# %% [markdown]
# ## 9. Нестабильность генетического поиска
#
# Тот же запуск с другим `random_seed`: другая стартовая популяция и мутации — другой победитель.

# %% cell_uid="82e306dc" last_seq_id=609 kernel_session_id="989229d1-c88a8c0ecf6703d5152b8ed0" cleared_seq_id=0 cleared_kernel_session_id="" last_execution_id="fd75869f-1727-4a1b-8647-4bb6665d69db"
for seed in [1, 2]:
    fit_autots(f"MASE, seed={seed}", random_seed=seed, **MASE_ONLY)
pd.DataFrame(results).T.loc[["MASE как метрика отбора", "MASE, seed=1", "MASE, seed=2"]]

# %% [markdown]
# ## 10. Итоги

# %% cell_uid="ef953b27" last_seq_id=614 kernel_session_id="989229d1-c88a8c0ecf6703d5152b8ed0" cleared_seq_id=0 cleared_kernel_session_id="" last_execution_id="44e8e971-2a8e-4f32-a805-13994db44523"
pd.DataFrame(results).T.astype({"MASE": float, "время fit, с": float}).round(3).sort_values("MASE")

# %% [markdown]
# - AutoTS ищет не только модель, но и предобработку ряда; кандидат — шаблон «преобразования + модель + параметры».
# - Результат определяется метрикой отбора: `metric_weighting` и `custom_metric` — первое, что стоит настроить.
# - `horizontal`-ансамбль выбирает модель для каждого ряда отдельно — альтернатива одной глобальной модели.
# - Генетический поиск стохастичен: при малом числе поколений победитель зависит от `random_seed`. Найденные
#   шаблоны стоит сохранять и переиспользовать.

# %% [markdown]
# ## Для самостоятельного изучения
#
# - `future_regressor` в `fit` / `predict` — экзогенные признаки;
# - `ensemble="mosaic"` — своя модель не только для каждого ряда, но и для каждого шага горизонта;
# - `model.plot_validations()` — прогнозы лучших шаблонов на окнах валидации;
# - `subset=N` — поиск на подвыборке из N рядов для ускорения на больших наборах.
