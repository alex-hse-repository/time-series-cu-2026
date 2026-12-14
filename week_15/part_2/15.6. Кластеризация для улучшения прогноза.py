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
    # !uv pip install -r pyproject.toml --group clustering --system -q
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
# Формально, для ряда $i$ и лагов $p$:
#
# | Подход | Модель | Обучающие данные |
# |---|---|---|
# | локальная | $\hat y_{i,t+1} = f_i(y_{i,t}, \dots, y_{i,t-p+1}, x_{i,t})$ | только ряд $i$ |
# | на группу | $\hat y_{i,t+1} = f_{g(i)}(y_{i,t}, \dots, y_{i,t-p+1}, x_{i,t}, i)$ | все ряды группы $g(i)$ |
# | глобальная | $\hat y_{i,t+1} = f(y_{i,t}, \dots, y_{i,t-p+1}, x_{i,t}, i)$ | все ряды |
#
# Глобальная модель обучается на всех рядах сразу: данных больше, общие закономерности (реакция на температуру,
# недельный цикл) выучиваются один раз. Но непохожие ряды могут мешать друг другу: одна функция $f$ должна
# описывать сразу всю неоднородность пула. Группировка — компромисс: функция $g$, отображающая ряд в группу,
# задаётся доменным признаком или находится кластеризацией. Сравним эти варианты на одном протоколе.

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
#   каждый ряд масштабируется своим `StandardScaler` внутри форкастера ($\tilde y_{i,t} = (y_{i,t} - \mu_i)/\sigma_i$,
#   $\mu_i, \sigma_i$ — по train), номер ряда — категориальный признак модели. Обучающая выборка — строки
#   «(ряд $i$, момент $t$) → $\tilde y_{i,t+1}$» всех рядов группы;
# - прогноз рекурсивный: модель предсказывает один шаг, прогноз подставляется в лаги для следующего шага,
#   $\hat y_{t+h} = f(\hat y_{t+h-1}, \dots, \hat y_{t+1}, y_t, \dots)$;
# - бэктест: 92 дня теста режутся на окна по 7 дней, модель обучена один раз на train (без переобучения),
#   в начале каждого окна лаги берутся из фактических значений;
# - метрики по каждому зданию $i$ — MAE и MASE:
#
# $$\mathrm{MAE}_i = \frac{1}{H}\sum_{t \in \text{test}} |y_{i,t} - \hat y_{i,t}|, \qquad
# \mathrm{MASE}_i = \frac{\mathrm{MAE}_i}{\frac{1}{T-7}\sum_{t=8}^{T} |y_{i,t} - y_{i,t-7}|},$$
#
#   $H = 92$ — длина теста, $T$ — длина train, знаменатель — MAE недельного наивного прогноза на train. Здания отличаются по масштабу на порядки, поэтому
#   средняя MAE определяется крупными зданиями, а MASE сравнима между зданиями: MASE < 1 — модель лучше наивного
#   прогноза на истории.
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
# Каждое здание описываем вектором из 22 признаков catch22 (автокорреляции, распределение значений, длины серий, ...),
# признаки стандартизуем и кластеризуем k-means — минимизация $\sum_k \sum_{x \in C_k} \lVert \phi(x) - c_k \rVert^2$.
# Признаки считаем по z-нормализованным train-рядам: группируем по динамике, а не по масштабу (масштаб форкастер
# снимает сам).
#
# Число кластеров выбираем по **silhouette**: для объекта $i$ из кластера $C$ $a(i)$ — среднее расстояние до своего
# кластера, $b(i)$ — до ближайшего чужого, $s(i) = \frac{b(i) - a(i)}{\max\{a(i), b(i)\}} \in [-1, 1]$; итог —
# среднее по объектам. Чем ближе к 1, тем лучше кластеры отделены друг от друга.
# Число кластеров фиксируем одинаковым для всех методов кластеризации — `K = 4`.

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
# **DTW** сравнивает ряды с учётом локальных сдвигов во времени: ищет путь выравнивания $\pi$ (пары индексов
# $(i, j)$ от $(1, 1)$ до $(n, n)$, шаги $(+1, 0)$, $(0, +1)$, $(+1, +1)$), минимизирующий
#
# $$\mathrm{DTW}(x, y) = \min_\pi \sum_{(i, j) \in \pi} (x_i - y_j)^2,$$
#
# динамическим программированием $D(i, j) = (x_i - y_j)^2 + \min\{D(i-1, j), D(i, j-1), D(i-1, j-1)\}$ за $O(n^2)$.
# **Окно Сакоэ–Чибы** $|i - j| \le w$ разрешает сдвиг не больше $w$ точек и сокращает расчёт до $O(nw)$.
# Для $N$ рядов матрица попарных расстояний — $N(N-1)/2$ таких расчётов, поэтому окно здесь решающее.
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
# Матрицу кормим **агломеративной кластеризации**: начинаем с одноэлементных кластеров и на каждом шаге сливаем два
# ближайших; разрез дерева слияний на `K` кластеров даёт разбиение. Расстояние между кластерами задаёт связь:
#
# - `average`: $d(A, B) = \frac{1}{|A||B|}\sum_{a \in A}\sum_{b \in B} d(a, b)$;
# - `ward`: сливаем пару, слияние которой меньше всего увеличивает внутрикластерную сумму квадратов,
#   $\Delta(A, B) = \frac{|A||B|}{|A| + |B|}\lVert \bar a - \bar b \rVert^2$. По матрице расстояний она считается
#   рекуррентно (формула Ланса–Уильямса) — сами ряды не нужны.
#
# Связь `average` на этих данных отделяет несколько зданий-выбросов в отдельные кластеры и оставляет один огромный,
# поэтому используем `ward`: она штрафует слияние больших кластеров и даёт группы сопоставимых размеров. Формально
# ward рассчитана на евклидово расстояние, на матрице DTW это эвристика.

# %%
Z = linkage(squareform(D, checks=False), method="ward")
dtw_clusters = pd.Series(fcluster(Z, t=K, criterion="maxclust"), index=series.columns)
print("размеры:", dtw_clusters.value_counts().sort_index().tolist())
print(f"silhouette: {silhouette_score(D, dtw_clusters, metric='precomputed'):.3f}")

# %% [markdown]
# **k-Shape** — k-means с расстоянием, инвариантным к сдвигу ряда целиком. Shape-based distance:
#
# $$\mathrm{SBD}(x, y) = 1 - \max_s \frac{\mathrm{CC}_s(x, y)}{\lVert x \rVert\, \lVert y \rVert}, \qquad
# \mathrm{CC}_s(x, y) = \sum_t x_{t+s}\, y_t,$$
#
# — единица минус максимальная нормированная кросс-корреляция по всем сдвигам $s$; все сдвиги считаются через FFT
# за $O(n \log n)$. Центроид кластера — ряд, максимально коррелирующий с выровненными по сдвигу рядами кластера:
# собственный вектор матрицы $Q^\top \big(\sum_i x_i x_i^\top\big) Q$ с наибольшим собственным значением
# ($Q = I - \frac{1}{n}\mathbf{1}\mathbf{1}^\top$ центрирует ряд).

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
# экзогенный признак: $\hat y_{i,t+1} = f(y_{i,t}, \dots, y_{i,t-p+1}, x_{i,t}, i, g(i))$. Модель по-прежнему
# обучается на всех рядах, но деревья LightGBM могут делать разбиения по кластеру — то есть строить разные ветви
# для разных групп там, где это уменьшает ошибку, и общие — там, где группы ведут себя одинаково.
# «Модель на кластер» — крайний случай, когда разбиение по кластеру стоит в корне каждого дерева.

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
#
# Парный бутстрап: для каждого здания $i$ считаем разницу $\delta_i = \mathrm{MASE}_i^{\text{стратегия}} -
# \mathrm{MASE}_i^{\text{глобальная}}$ (сравниваем две стратегии на **одних и тех же** зданиях — так убирается
# разброс сложности между зданиями). $B = 2000$ раз выбираем $N$ зданий с возвращением и считаем среднее
# $\bar\delta^{(b)}$ по выборке. 2.5% и 97.5% перцентили $\{\bar\delta^{(b)}\}_{b=1}^{B}$ — границы 95% ДИ для
# средней разницы $\bar\delta = \frac{1}{N}\sum_i \delta_i$. $\bar\delta < 0$ — стратегия в среднем лучше глобальной
# модели.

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
