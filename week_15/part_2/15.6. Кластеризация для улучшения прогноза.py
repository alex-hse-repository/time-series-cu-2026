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
    # !uv pip install -r pyproject.toml --system -q
    os.kill(os.getpid(), 9)  # force runtime restart

# %% [markdown]
# # Кластеризация для улучшения прогноза
#
# Когда рядов сотни, есть спектр вариантов:
#
# - **локальные модели** — своя модель на каждый ряд;
# - **модели на группу** — одна глобальная модель на группу похожих рядов;
# - **одна глобальная модель** на все ряды.
#
# Глобальная модель обучается на всех рядах сразу, но непохожие ряды могут мешать друг другу. Группировка — компромисс.
# Группу можно задать доменным признаком или найти кластеризацией. Сравним эти варианты на одном протоколе.

# %%
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from aeon.clustering import KShape
from aeon.distances import dtw_pairwise_distance
from aeon.transformations.collection.feature_based import Catch22
from lightgbm import LGBMRegressor
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from skforecast.datasets import fetch_dataset
from skforecast.model_selection import TimeSeriesFold, backtesting_forecaster_multiseries
from skforecast.recursive import ForecasterRecursiveMultiSeries

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
SEED = 0

# %% [markdown]
# ## 1. Данные
#
# Соревнование ASHRAE — Great Energy Predictor III: суточное потребление электроэнергии 1214 зданий за 2016 год,
# погода (температура воздуха) и тип здания `primary_use`.

# %%
data = fetch_dataset("ashrae_daily", verbose=False).sort_values(["building_id", "timestamp"])
data["air_temperature"] = data.groupby("building_id")["air_temperature"].transform(lambda s: s.ffill().bfill())

series = data.pivot_table(index="timestamp", columns="building_id", values="meter_reading").asfreq("D")
temperature = data.pivot_table(index="timestamp", columns="building_id", values="air_temperature").asfreq("D")
primary_use = data.groupby("building_id")["primary_use"].first().astype(str)

# Здания с практически постоянным потреблением на train исключаем: для них MASE не определена
END_TRAIN = "2016-09-30"
naive_scale = series.loc[:END_TRAIN].diff(7).abs().mean()  # MAE недельного наивного прогноза на train
keep = naive_scale.index[naive_scale > 1]
series, temperature, primary_use, naive_scale = series[keep], temperature[keep], primary_use[keep], naive_scale[keep]
print(series.shape)

# %% [markdown]
# Редкие типы зданий объединяем в `Other`.

# %%
counts = primary_use.value_counts()
primary_use = primary_use.where(primary_use.map(counts) >= 50, "Other")
primary_use.value_counts()

# %% [markdown]
# Внутри одного типа здания профили потребления сильно различаются: на графиках — z-нормализованные ряды
# (каждый ряд центрирован и отнормирован на своё стандартное отклонение), по 30 случайных зданий каждого типа.

# %%
train = series.loc[:END_TRAIN]
train_z = (train - train.mean()) / train.std()

fig, axes = plt.subplots(2, 3, figsize=(14, 5), sharex=True, sharey=True)
for ax, (use, ids) in zip(axes.flat, primary_use.groupby(primary_use).groups.items()):
    sample = pd.Index(ids).to_series().sample(min(30, len(ids)), random_state=SEED)
    ax.plot(train_z[sample].rolling(7).mean(), color="grey", alpha=0.3, lw=0.7)
    ax.set_title(f"{use} ({len(ids)})")
fig.suptitle("z-нормализованное потребление (скользящее среднее за неделю)")
fig.autofmt_xdate()
plt.tight_layout()

# %% [markdown]
# ## 2. Протокол
#
# - train — январь–сентябрь, test — октябрь–декабрь (92 дня);
# - модель — `ForecasterRecursiveMultiSeries` + LightGBM: лаги 1–14, день недели, температура воздуха;
#   ряды масштабируются `StandardScaler` внутри форкастера, номер ряда — признак модели;
# - бэктест: горизонт 7 дней, без переобучения;
# - метрики по каждому зданию: MAE и MASE (MAE, нормированная на MAE недельного наивного прогноза на train).
#   Здания отличаются по масштабу на порядки, поэтому средняя MAE определяется крупными зданиями, а MASE сравнима
#   между зданиями.
#
# **Кластеризация строится только по train-части рядов**: иначе группы «подглядывают» в тестовый период.
#
# Каждая стратегия — это разбиение зданий на группы (`pd.Series`: здание → группа). Функция `evaluate_grouping`
# обучает свою модель на каждую группу и возвращает метрики по зданиям.

# %%
dow = series.index.dayofweek
calendar = pd.DataFrame({"dow_sin": np.sin(2 * np.pi * dow / 7), "dow_cos": np.cos(2 * np.pi * dow / 7)}, index=series.index)
exog = {b: calendar.assign(air_temperature=temperature[b]) for b in series.columns}

test = series.loc[END_TRAIN:].iloc[1:]


def building_metrics(pred):
    """pred: DataFrame (дата × здание) → MAE и MASE по зданиям."""
    mae = (pred - test).abs().mean()
    return pd.DataFrame({"MAE": mae, "MASE": mae / naive_scale})


def make_forecaster():
    return ForecasterRecursiveMultiSeries(
        LGBMRegressor(n_estimators=300, learning_rate=0.05, random_state=SEED, verbose=-1),
        lags=14,
        transformer_series=StandardScaler(),
    )


def evaluate_grouping(groups, exog=exog):
    """Отдельная глобальная модель на каждую группу зданий → метрики по зданиям."""
    cv = TimeSeriesFold(steps=7, initial_train_size=END_TRAIN, refit=False, verbose=False)
    preds = []
    for _, ids in groups.groupby(groups).groups.items():
        _, pred = backtesting_forecaster_multiseries(
            make_forecaster(),
            series={b: series[b] for b in ids},
            exog={b: exog[b] for b in ids},
            cv=cv,
            metric="mean_absolute_error",
            show_progress=False,
            suppress_warnings=True,
        )
        preds.append(pred)
    pred = pd.concat(preds).reset_index().pivot(index="index", columns="level", values="pred")
    return building_metrics(pred)


results = {}


def summarize(results):
    return pd.DataFrame(
        {
            name: {
                "число групп": n_groups,
                "MAE (среднее)": m["MAE"].mean(),
                "MASE (среднее)": m["MASE"].mean(),
                "MASE (медиана)": m["MASE"].median(),
                "время, с": seconds,
            }
            for name, (m, n_groups, seconds) in results.items()
        }
    ).T.round(3)


def run_strategy(name, groups, **kwargs):
    start = time.perf_counter()
    results[name] = (evaluate_grouping(groups, **kwargs), groups.nunique(), time.perf_counter() - start)
    return summarize(results)


# %% [markdown]
# ## 3. Бейзлайны
#
# - сезонный наивный прогноз: значение неделю назад;
# - одна глобальная модель на все здания;
# - модели по типу здания `primary_use`.

# %%
results["сезонный наивный (неделя)"] = (building_metrics(series.shift(7).loc[test.index]), 0, 0.0)
run_strategy("одна глобальная модель", pd.Series("all", index=series.columns))
run_strategy("по primary_use", primary_use)

# %% [markdown]
# ## 4. Кластеры по признакам: catch22
#
# Признаки считаем по z-нормализованным train-рядам: группируем по динамике, а не по масштабу (масштаб форкастер
# снимает сам). Число кластеров фиксируем одинаковым для всех методов кластеризации — `K = 4`.

# %%
K = 4
X = train_z.T.to_numpy()  # (n_buildings, n_days)

features = StandardScaler().fit_transform(np.nan_to_num(Catch22().fit_transform(X)))
for k in range(2, 9):
    labels = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(features)
    print(f"k={k}: silhouette={silhouette_score(features, labels):.3f}, размеры={np.bincount(labels).tolist()}")

# %% [markdown]
# Silhouette низкая при любом k: чётко разделённых групп в пространстве признаков нет.

# %%
c22_clusters = pd.Series(KMeans(n_clusters=K, n_init=10, random_state=SEED).fit_predict(features), index=series.columns)
pd.crosstab(primary_use, c22_clusters, rownames=["primary_use"], colnames=["кластер catch22"])

# %%
run_strategy("кластеры catch22", c22_clusters)

# %% [markdown]
# ## 5. Кластеры по форме: DTW и k-Shape
#
# Матрица DTW по z-нормализованным рядам с окном 2% (±7 дней) считается за секунды. Для контраста — время
# полной матрицы без окна на подвыборке из 200 зданий.

# %%
start = time.perf_counter()
dtw_pairwise_distance(X[:200])
print(f"полная DTW, 200 зданий: {time.perf_counter() - start:.1f} с")

start = time.perf_counter()
D = dtw_pairwise_distance(X, window=0.02)
print(f"DTW с окном, все {len(X)} зданий: {time.perf_counter() - start:.1f} с")

# %% [markdown]
# Иерархическая кластеризация: связь `average` на этих данных отделяет несколько зданий-выбросов в отдельные кластеры
# и оставляет один огромный, поэтому используем `ward` (формально она рассчитана на евклидово расстояние,
# на матрице DTW это эвристика).

# %%
Z = linkage(squareform(D, checks=False), method="ward")
dtw_clusters = pd.Series(fcluster(Z, t=K, criterion="maxclust"), index=series.columns)
print("размеры:", dtw_clusters.value_counts().sort_index().tolist())
print(f"silhouette: {silhouette_score(D, dtw_clusters, metric='precomputed'):.3f}")

# %%
start = time.perf_counter()
kshape = KShape(n_clusters=K, n_init=3, random_state=SEED).fit(X)
kshape_clusters = pd.Series(kshape.labels_, index=series.columns)
print(f"k-Shape: {time.perf_counter() - start:.1f} с, размеры: {np.bincount(kshape.labels_).tolist()}")

# %% [markdown]
# Как выглядят кластеры DTW: средний z-нормализованный профиль кластера (скользящее среднее за неделю).

# %%
fig, axes = plt.subplots(1, K, figsize=(14, 2.8), sharey=True)
for ax, c in zip(axes, sorted(dtw_clusters.unique())):
    members = train_z.loc[:, dtw_clusters == c].rolling(7).mean()
    ax.plot(members.iloc[:, :50], color="grey", alpha=0.2, lw=0.6)
    ax.plot(members.mean(axis=1), color="red", lw=2)
    ax.set_title(f"кластер {c}: {members.shape[1]} зданий")
    ax.tick_params(axis="x", labelrotation=45)
plt.tight_layout()

# %% [markdown]
# Один из кластеров — здания с постоянным значением в феврале–марте: так в данных выглядят пропуски измерений.
# Кластеризация по форме выделяет и такие артефакты данных.

# %%
run_strategy("кластеры DTW (ward)", dtw_clusters)
run_strategy("кластеры k-Shape", kshape_clusters)

# %% [markdown]
# ## 6. Кластер как признак
#
# Вместо отдельных моделей можно оставить одну глобальную модель и передать ей метку кластера как категориальный
# экзогенный признак.

# %%
exog_with_cluster = {
    b: exog[b].assign(cluster=pd.Categorical([dtw_clusters[b]] * len(series), categories=sorted(dtw_clusters.unique())))
    for b in series.columns
}
run_strategy("одна модель + кластер DTW как признак", pd.Series("all", index=series.columns), exog=exog_with_cluster)

# %% [markdown]
# ## 7. Значима ли разница?
#
# Сравниваем каждую стратегию с одной глобальной моделью по зданиям:
#
# - доля зданий, где MASE стратегии ниже;
# - средняя разница MASE и её 95% доверительный интервал (парный бутстрап по зданиям). Интервал, накрывающий 0,
#   означает, что разница не отличима от шума.

# %%
rng = np.random.default_rng(SEED)
base = results["одна глобальная модель"][0]["MASE"]
idx = rng.integers(0, len(base), size=(2000, len(base)))  # бутстрап-выборки зданий

rows = {}
for name, (m, _, _) in results.items():
    if name in ("одна глобальная модель", "сезонный наивный (неделя)"):
        continue
    diff = (m["MASE"] - base).to_numpy()
    boot = diff[idx].mean(axis=1)
    rows[name] = {
        "доля зданий лучше": (diff < 0).mean(),
        "ΔMASE": diff.mean(),
        "95% ДИ, от": np.percentile(boot, 2.5),
        "95% ДИ, до": np.percentile(boot, 97.5),
    }
pd.DataFrame(rows).T.round(4)

# %% [markdown]
# Выводы:
#
# - Все варианты LightGBM лучше сезонного наивного прогноза (средняя MASE ≈ 1.10 против 1.14).
# - Группировка зданий на этих данных значимого выигрыша не дала: у кластеров catch22, `primary_use` и кластера
#   как признака доверительный интервал разницы накрывает 0; модели на кластерах DTW и k-Shape немного хуже одной
#   глобальной модели.
# - Средние и доли расходятся: k-Shape улучшает больше половины зданий и медианную MASE, но на части зданий ошибка
#   растёт сильнее, и средняя разница положительна. Сравнивать стратегии нужно по распределению ошибок по рядам,
#   а не по одной средней.
# - Кластеризация — гипотеза, которую проверяют на честном протоколе: группы строятся только по train,
#   разница оценивается с учётом шума.
