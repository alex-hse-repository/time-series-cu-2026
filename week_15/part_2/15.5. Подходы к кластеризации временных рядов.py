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
# # Подходы к кластеризации временных рядов
#
# Кластеризация ряда складывается из четырёх решений:
#
# 1. **представление** — сам ряд, его признаки или латентный вектор;
# 2. **мера расстояния** — евклидова, эластичная (DTW), на основе кросс-корреляции (SBD);
# 3. **алгоритм** — k-means, k-medoids, иерархическая, SOM, ...;
# 4. **прототип** — чем представлен кластер: средним, медоидом, специальным центроидом.
#
# Таксономия из обзора [Paparrizos et al. (2024), *Bridging the Gap: A Decade Review of Time-Series Clustering Methods*](https://arxiv.org/html/2412.20582v1):
#
# | Группа | Идея | Примеры |
# |---|---|---|
# | Distance-based | сырые ряды + подходящее расстояние | k-means/k-medoids с DTW, k-Shape, иерархическая |
# | Distribution-based | ряд → признаки / модель / плотность | catch22 + k-means, кластеризация по параметрам ARIMA, DBSCAN |
# | Subsequence-based | кластеры по характерным подпоследовательностям | шейплеты |
# | Representation learning | ряд → латентный вектор нейросети | автоэнкодер + k-means |
#
# Ниже проходим по нескольким комбинациям этих решений на одном датасете и сравниваем, что каждая даёт.

# %%
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from aeon.clustering import KShape, TimeSeriesKMeans, TimeSeriesKMedoids
from aeon.datasets import load_classification
from aeon.distances import dtw_alignment_path, dtw_cost_matrix, dtw_pairwise_distance
from aeon.transformations.collection.feature_based import Catch22
from aeon.visualisation import plot_pairwise_distance_matrix
from minisom import MiniSom
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
SEED = 0

# %% [markdown]
# ## 1. Данные
#
# **Trace** из архива UCR: 200 рядов длины 275, 4 класса — сигналы датчиков атомной станции при разных переходных
# процессах. Внутри класса момент перехода сдвинут. Классы 1 и 2 — спад, различаются коротким пиком перед ним;
# классы 3 и 4 — рост, различаются колебанием после него. Метки используем **только для оценки качества**.
# Ряды в UCR уже z-нормализованы; на своих данных это первый шаг, иначе расстояние сравнивает уровень и масштаб, а не форму.

# %%
X, y = load_classification("Trace", extract_path="data")
X = X[:, 0, :]  # (n_series, n_timepoints)
y = y.astype(int)
K = len(np.unique(y))
print(X.shape, np.bincount(y)[1:])

# %%
fig, axes = plt.subplots(1, K, figsize=(14, 2.8), sharey=True)
for ax, cls in zip(axes, np.unique(y)):
    ax.plot(X[y == cls][:8].T, lw=0.8)
    ax.set_title(f"класс {cls}")
plt.tight_layout()

# %% [markdown]
# ## 2. Как мерить качество
#
# - **ARI** (adjusted Rand index) — согласие кластеров с истинными метками: 1 — полное совпадение, ~0 — случайное разбиение.
#   Работает только когда метки есть.
# - **Silhouette** — насколько объект ближе к своему кластеру, чем к соседнему. Нужна только матрица расстояний,
#   поэтому на практике (меток нет) используют её — например, для выбора числа кластеров.
#
# Все результаты складываем в одну таблицу.

# %%
results = []


def evaluate(method, labels, seconds):
    results.append({"метод": method, "ARI": adjusted_rand_score(y, labels), "время, с": seconds})


def plot_clusters(X, labels, centers=None, title=""):
    """Ряды каждого кластера (серым) и прототип кластера (красным)."""
    clusters = np.unique(labels)
    fig, axes = plt.subplots(1, len(clusters), figsize=(14, 2.6), sharey=True)
    for i, (ax, c) in enumerate(zip(axes, clusters)):
        ax.plot(X[labels == c].T, color="grey", alpha=0.2, lw=0.6)
        center = X[labels == c].mean(axis=0) if centers is None else centers[i]
        ax.plot(center, color="red", lw=2)
        ax.set_title(f"кластер {c}: {np.sum(labels == c)} рядов")
    fig.suptitle(title)
    plt.tight_layout()


# %% [markdown]
# ## 3. Евклидово расстояние + k-means
#
# Ряд длины 275 — точка в $\mathbb{R}^{275}$, сравниваем поточечно.

# %%
start = time.perf_counter()
kmeans = KMeans(n_clusters=K, n_init=10, random_state=SEED).fit(X)
evaluate("k-means, евклид", kmeans.labels_, time.perf_counter() - start)

# %%
plot_clusters(X, kmeans.labels_, kmeans.cluster_centers_, "k-means, евклид: центроид = поточечное среднее")

# %% [markdown]
# Поточечное среднее рядов со сдвинутыми переходами — это «ступенька», размазанная по всему диапазону сдвигов.
# Такой центроид не похож ни на один ряд, а евклидово расстояние считает сдвинутые копии одной формы далёкими.

# %% [markdown]
# ## 4. DTW: эластичное расстояние
#
# Dynamic Time Warping ищет выравнивание двух рядов (warping path) — какой точке одного ряда соответствует какая точка
# другого, — минимизирующее суммарное расстояние. Окно Сакоэ–Чибы (`window` — доля длины ряда) ограничивает,
# насколько далеко путь может уходить от диагонали: защищает от патологических выравниваний и ускоряет расчёт.

# %%
a, b = X[y == 3][0], X[y == 3][1]
cost = dtw_cost_matrix(a, b, window=0.1)
path, dist = dtw_alignment_path(a, b, window=0.1)
print(f"евклид: {np.linalg.norm(a - b):.2f}, DTW: {np.sqrt(dist):.2f}")
plot_pairwise_distance_matrix(cost, a, b, path);

# %%
cost = dtw_cost_matrix(a, b, window=0.3)
path, dist = dtw_alignment_path(a, b, window=0.5)
print(f"евклид: {np.linalg.norm(a - b):.2f}, DTW: {np.sqrt(dist):.2f}")
plot_pairwise_distance_matrix(cost, a, b, path);

# %% [markdown]
# Чтобы использовать DTW в k-means, нужно уметь считать центроид. Поточечное среднее под DTW смысла не имеет, поэтому
# есть два решения:
#
# - **DBA** (DTW Barycenter Averaging) — центроид, который минимизирует сумму DTW-расстояний до рядов кластера
#   (`averaging_method="ba"`);
# - **k-medoids** — прототип = реальный ряд из кластера; нужна только матрица расстояний.

# %%
dtw_params = {"window": 0.1}

start = time.perf_counter()
km_dtw_mean = TimeSeriesKMeans(
    n_clusters=K, distance="dtw", distance_params=dtw_params, averaging_method="mean", n_init=1, max_iter=20, random_state=SEED
).fit(X)
evaluate("k-means, DTW + среднее", km_dtw_mean.labels_, time.perf_counter() - start)

start = time.perf_counter()
km_dba = TimeSeriesKMeans(
    n_clusters=K, distance="dtw", distance_params=dtw_params, averaging_method="ba", n_init=1, max_iter=20, random_state=SEED
).fit(X)
evaluate("k-means, DTW + DBA", km_dba.labels_, time.perf_counter() - start)

start = time.perf_counter()
kmedoids = TimeSeriesKMedoids(n_clusters=K, distance="dtw", distance_params=dtw_params, random_state=SEED).fit(X)
evaluate("k-medoids, DTW", kmedoids.labels_, time.perf_counter() - start)

pd.DataFrame(results).round(3)

# %%
plot_clusters(X, km_dtw_mean.labels_, km_dtw_mean.cluster_centers_[:, 0], "DTW + поточечное среднее")
plot_clusters(X, km_dba.labels_, km_dba.cluster_centers_[:, 0], "DTW + DBA")
plot_clusters(X, kmedoids.labels_, kmedoids.cluster_centers_[:, 0], "DTW + медоид")

# %% [markdown]
# ## 5. k-Shape
#
# k-Shape (Paparrizos & Gravano, 2015) использует **shape-based distance**:
#
# $$\mathrm{SBD}(x, y) = 1 - \max_s \frac{\mathrm{CC}_s(x, y)}{\lVert x\rVert \, \lVert y\rVert},$$
#
# где $\mathrm{CC}_s$ — кросс-корреляция при сдвиге $s$. Расстояние инвариантно к сдвигу и масштабу и считается через
# FFT за $O(n \log n)$ против $O(n^2)$ у DTW. Центроид — решение задачи на собственный вектор (shape extraction).

# %%
start = time.perf_counter()
kshape = KShape(n_clusters=K, n_init=5, random_state=SEED).fit(X)
evaluate("k-Shape", kshape.labels_, time.perf_counter() - start)
plot_clusters(X, kshape.labels_, kshape.cluster_centres_[:, 0], "k-Shape")

# %% [markdown]
# ## 6. Иерархическая кластеризация по матрице DTW
#
# Матрицу попарных расстояний считаем один раз — дальше её можно переиспользовать: дендрограмма, разрезы на любое
# число кластеров, silhouette. Для большого числа рядов это основной способ использовать DTW.

# %%
start = time.perf_counter()
D = dtw_pairwise_distance(X, window=0.1)
print(f"матрица DTW {D.shape}: {time.perf_counter() - start:.1f} с")

Z = linkage(squareform(D, checks=False), method="average")
hier_labels = fcluster(Z, t=K, criterion="maxclust")
evaluate("иерархическая (average), DTW", hier_labels, time.perf_counter() - start)

fig, ax = plt.subplots(figsize=(14, 3.5))
dendrogram(Z, truncate_mode="lastp", p=30, ax=ax)
ax.set_title("Дендрограмма (последние 30 слияний)");

# %% [markdown]
# Без меток число кластеров выбирают по внутренним метрикам. Silhouette по той же матрице DTW для разных разрезов
# (максимум не обязан совпадать с числом истинных классов: метрика оценивает разделимость в выбранном расстоянии):

# %%
silhouettes = {k: silhouette_score(D, fcluster(Z, t=k, criterion="maxclust"), metric="precomputed") for k in range(2, 9)}
pd.Series(silhouettes, name="silhouette").rename_axis("k").to_frame().T.round(3)

# %% [markdown]
# ## 7. Признаки вместо формы: catch22
#
# Другой путь — представить ряд вектором признаков и кластеризовать векторы обычными методами. catch22 — 22 признака
# (автокорреляции, распределение значений, длины серий, ...). Сдвиги во времени на большинство из них не влияют,
# и ряды могут быть разной длины.

# %%
start = time.perf_counter()
features = StandardScaler().fit_transform(np.nan_to_num(Catch22().fit_transform(X)))
c22_labels = KMeans(n_clusters=K, n_init=10, random_state=SEED).fit_predict(features)
evaluate("catch22 + k-means", c22_labels, time.perf_counter() - start)

# %%
proj = PCA(n_components=2).fit_transform(features)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True, sharey=True)
for ax, labels, title in [(axes[0], c22_labels, "кластеры"), (axes[1], y, "истинные классы")]:
    ax.scatter(proj[:, 0], proj[:, 1], c=labels, cmap="tab10", s=15)
    ax.set_title(f"catch22 → PCA: {title}")
plt.tight_layout()

# %% [markdown]
# ## 8. Self-Organizing Map
#
# SOM — решётка нейронов, у каждого свой вектор-прототип той же длины, что ряд. На каждом шаге берём ряд, находим
# ближайший прототип (победителя) и подтягиваем к ряду его и его **соседей по решётке** — тем сильнее, чем ближе
# сосед. Радиус соседства и шаг со временем уменьшаются. В итоге соседние узлы хранят похожие прототипы,
# и решётка становится картой всего множества рядов.
#
# Узлов обычно больше, чем кластеров: каждый узел — микрокластер. Чтобы получить K кластеров, прототипы узлов
# кластеризуют ещё раз (здесь — k-means).

# %%
grid = 4
start = time.perf_counter()
som = MiniSom(grid, grid, X.shape[1], sigma=1.0, learning_rate=0.5, random_seed=SEED)
som.pca_weights_init(X)
som.train(X, num_iteration=5000, random_order=True)

prototypes = som.get_weights().reshape(grid * grid, -1)
node_cluster = KMeans(n_clusters=K, n_init=10, random_state=SEED).fit_predict(prototypes)
node_of_series = np.array([np.ravel_multi_index(som.winner(x), (grid, grid)) for x in X])
som_labels = node_cluster[node_of_series]
evaluate("SOM 4×4 + k-means по узлам", som_labels, time.perf_counter() - start)

# %%
fig, axes = plt.subplots(grid, grid, figsize=(12, 8), sharex=True, sharey=True)
for node, ax in enumerate(axes.flat):
    ax.plot(X[node_of_series == node].T, color="grey", alpha=0.3, lw=0.6)
    ax.plot(prototypes[node], color=plt.cm.tab10(node_cluster[node]), lw=2)
    ax.set_title(f"узел {node}: {np.sum(node_of_series == node)}", fontsize=8)
fig.suptitle("Карта SOM: прототипы узлов (цвет — кластер узла) и попавшие в узел ряды")
plt.tight_layout()

# %% [markdown]
# ## 9. Итоги

# %%
pd.DataFrame(results).set_index("метод").round(3).sort_values("ARI", ascending=False)

# %% [markdown]
# Тот же набор методов на ещё двух датасетах UCR:
#
# - **CBF** — 930 рядов × 128, 3 класса (cylinder / bell / funnel), начало и длительность события случайны;
# - **SyntheticControl** — 600 рядов × 60, 6 классов (норма, цикл, рост, спад, сдвиг вверх, сдвиг вниз).

# %%
def cluster_all(X, k):
    """Все методы ноутбука → словарь {метод: метки}."""
    D = dtw_pairwise_distance(X, window=0.1)
    feats = StandardScaler().fit_transform(np.nan_to_num(Catch22().fit_transform(X)))
    return {
        "k-means, евклид": KMeans(k, n_init=10, random_state=SEED).fit_predict(X),
        "k-means, DTW + DBA": TimeSeriesKMeans(
            k, distance="dtw", distance_params=dtw_params, averaging_method="ba", n_init=1, max_iter=20, random_state=SEED
        ).fit_predict(X),
        "k-medoids, DTW": TimeSeriesKMedoids(k, distance="dtw", distance_params=dtw_params, random_state=SEED).fit_predict(X),
        "k-Shape": KShape(k, n_init=5, random_state=SEED).fit_predict(X),
        "иерархическая (average), DTW": fcluster(linkage(squareform(D, checks=False), "average"), k, "maxclust"),
        "catch22 + k-means": KMeans(k, n_init=10, random_state=SEED).fit_predict(feats),
    }


summary = {}
for name in ["Trace", "CBF", "SyntheticControl"]:
    X_d, y_d = load_classification(name, extract_path="data")
    X_d, y_d = X_d[:, 0, :], y_d.astype(int)
    labels = cluster_all(X_d, len(np.unique(y_d)))
    summary[name] = {method: adjusted_rand_score(y_d, lab) for method, lab in labels.items()}

pd.DataFrame(summary).style.format("{:.3f}").highlight_max(axis=0, color="lightgreen")

# %% [markdown]
# Выводы:
#
# - Универсально лучшего метода нет: на каждом датасете выигрывает свой. Выбор представления и расстояния
#   определяется тем, чем различаются ряды.
# - Trace: классы различаются локальной деталью (пик, колебание), а не формой перехода. Расстояния по форме реагируют
#   в первую очередь на момент и уровень перехода; признаки catch22 ловят деталь — ARI 0.99.
# - DTW поднимает k-means с 0.33 (евклид) до 0.47–0.54; прототип важен: с DBA и медоидом качество выше, чем
#   с поточечным средним.
# - CBF (сдвиг и растяжение одного события) — выигрывает k-Shape; SyntheticControl — DTW + DBA.
# - Матрицу DTW выгодно считать один раз: на ней работают иерархическая кластеризация, k-medoids и silhouette.

# %% [markdown]
# ## Для самостоятельного изучения: deep-кластеризация
#
# Representation learning: нейросеть (обычно автоэнкодер) сжимает ряд в латентный вектор, k-means работает
# в латентном пространстве. В aeon такие кластеризаторы лежат в `aeon.clustering.deep_learning` (нужен `tensorflow`):
#
# ```python
# from aeon.clustering import TimeSeriesKMeans
# from aeon.clustering.deep_learning import AEFCNClusterer
#
# model = AEFCNClusterer(estimator=TimeSeriesKMeans(n_clusters=4, distance="euclidean"), n_epochs=100)
# labels = model.fit_predict(X)
# ```
