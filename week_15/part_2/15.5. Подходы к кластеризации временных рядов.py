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
# Ряды в UCR уже z-нормализованы; на своих данных это первый шаг, иначе расстояние сравнивает уровень и масштаб, а не форму:
#
# $$\hat{x}_t = \frac{x_t - \mu_x}{\sigma_x}, \qquad \mu_x = \frac{1}{n}\sum_{t=1}^{n} x_t, \quad
# \sigma_x = \sqrt{\frac{1}{n}\sum_{t=1}^{n} (x_t - \mu_x)^2}.$$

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
# Метрики бывают **внешние** (сравнивают разбиение с истинными метками) и **внутренние** (используют только данные
# и расстояния).
#
# **ARI** (adjusted Rand index) — внешняя метрика. Rand index — доля пар объектов, по которым два разбиения
# согласны (оба кладут пару в один кластер или оба — в разные). У случайного разбиения RI заметно больше нуля,
# поэтому его корректируют на ожидаемое значение. Через таблицу сопряжённости $n_{ij}$ (объекты класса $i$
# в кластере $j$), суммы по строкам $a_i$ и по столбцам $b_j$:
#
# $$\mathrm{ARI} = \frac{\sum_{ij}\binom{n_{ij}}{2} - E}{\tfrac{1}{2}\left[\sum_i \binom{a_i}{2} + \sum_j \binom{b_j}{2}\right] - E},
# \qquad E = \frac{\sum_i \binom{a_i}{2}\sum_j \binom{b_j}{2}}{\binom{n}{2}}.$$
#
# 1 — полное совпадение (с точностью до перенумерации кластеров), ≈0 — случайное разбиение, может быть отрицательным.
#
# **Silhouette** — внутренняя метрика. Для объекта $i$ из кластера $C$:
#
# $$a(i) = \frac{1}{|C|-1}\sum_{j \in C,\, j \ne i} d(i, j), \qquad
# b(i) = \min_{C' \ne C} \frac{1}{|C'|}\sum_{j \in C'} d(i, j), \qquad
# s(i) = \frac{b(i) - a(i)}{\max\{a(i), b(i)\}},$$
#
# $a(i)$ — среднее расстояние до своего кластера, $b(i)$ — до ближайшего чужого. $s(i) \in [-1, 1]$: близко к 1 —
# объект явно в своём кластере, около 0 — на границе, меньше 0 — ближе к чужому. Итог — среднее $s(i)$ по объектам.
# Нужна только матрица расстояний $d$, поэтому на практике (меток нет) используют её — например, для выбора числа
# кластеров.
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
# Ряд длины $n = 275$ — точка в $\mathbb{R}^{275}$, сравниваем поточечно:
#
# $$d_E(x, y) = \sqrt{\sum_{t=1}^{n} (x_t - y_t)^2}.$$
#
# k-means ищет $K$ центроидов $c_1, \dots, c_K$, минимизирующих сумму квадратов расстояний до ближайшего центроида:
#
# $$\min_{C_1, \dots, C_K,\; c_1, \dots, c_K} \sum_{k=1}^{K} \sum_{x \in C_k} d_E(x, c_k)^2.$$
#
# Алгоритм Ллойда чередует два шага до сходимости:
#
# 1. **назначение** — каждый ряд относим к ближайшему центроиду;
# 2. **обновление** — центроид кластера заменяем на поточечное среднее $c_k = \frac{1}{|C_k|}\sum_{x \in C_k} x$
#    (именно оно минимизирует сумму квадратов евклидовых расстояний).
#
# Результат зависит от начальных центроидов (k-means++), поэтому запуск повторяют `n_init` раз и берут лучший
# по целевой функции.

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
# другого, — минимизирующее суммарное расстояние.
#
# **Путь** $\pi = \big((i_1, j_1), \dots, (i_L, j_L)\big)$ — последовательность пар индексов от $(1, 1)$ до $(n, m)$,
# где каждый шаг — $(+1, 0)$, $(0, +1)$ или $(+1, +1)$. Одна точка может соответствовать нескольким точкам другого
# ряда — так путь «растягивает» и «сжимает» время. Евклидово расстояние — частный случай: путь строго по диагонали.
#
# $$\mathrm{DTW}(x, y) = \min_{\pi} \sum_{(i, j) \in \pi} (x_i - y_j)^2.$$
#
# Минимум ищется динамическим программированием по матрице накопленной стоимости $D$ размера $n \times m$:
#
# $$D(i, j) = (x_i - y_j)^2 + \min\{D(i-1, j),\; D(i, j-1),\; D(i-1, j-1)\}, \qquad D(0, 0) = 0,$$
#
# $\mathrm{DTW}(x, y) = D(n, m)$, сложность $O(nm)$; сам путь восстанавливается обратным проходом от $(n, m)$.
# В aeon `dtw_distance` возвращает сумму квадратов без корня, поэтому для сравнения с евклидом ниже берём $\sqrt{\cdot}$.
#
# **Окно Сакоэ–Чибы** разрешает только клетки $|i - j| \le w$ (в aeon `window` — доля длины ряда, $w = \text{window} \cdot n$).
# Оно ограничивает, насколько далеко путь может уходить от диагонали: защищает от патологических выравниваний
# (один пик ряда «съедает» половину другого) и сокращает расчёт до $O(nw)$. `window=0` — евклид, `window=1` — DTW
# без ограничений.
#
# На картинках ниже — матрица стоимостей и найденный путь для двух рядов одного класса с окном 10% и 50%.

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
# Чтобы использовать DTW в k-means, нужно уметь считать центроид. В шаге назначения k-means просто меняем
# расстояние на DTW. Шаг обновления сложнее: поточечное среднее минимизирует сумму квадратов **евклидовых**
# расстояний, а под DTW оно не оптимально — усредняются точки, которые DTW между собой не сопоставляет. Нужен
# центроид, минимизирующий
#
# $$c^* = \arg\min_{c} \sum_{x \in C_k} \mathrm{DTW}(c, x).$$
#
# Два решения:
#
# - **DBA** (DTW Barycenter Averaging, Petitjean et al., 2011; `averaging_method="ba"`) — итеративно приближает $c^*$:
#   1. выравниваем текущий центроид $c$ с каждым рядом кластера по DTW;
#   2. для каждой точки $c_t$ собираем все точки рядов, которые путь сопоставил с ней: $A_t = \{x_j : (t, j) \in \pi_x,\; x \in C_k\}$;
#   3. обновляем $c_t \leftarrow \operatorname{mean}(A_t)$ и повторяем.
#
#   Каждая итерация не увеличивает целевую функцию; центроид сохраняет форму рядов, а не размазывает её.
# - **k-medoids** — прототип ограничен реальными рядами кластера: медоид $\arg\min_{c \in C_k} \sum_{x \in C_k} d(c, x)$.
#   Нужна только матрица расстояний, подходит любое расстояние, прототип интерпретируем (это настоящий ряд).
#   В aeon по умолчанию — PAM (Partitioning Around Medoids): жадно пробует заменить медоид на не-медоид, пока замена
#   уменьшает суммарное расстояние; `method="alternate"` — схема Ллойда (назначение ↔ пересчёт медоида в кластере).
#
# Для сравнения запускаем и DTW с поточечным средним.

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
# k-Shape (Paparrizos & Gravano, 2015) — k-means со своим расстоянием и своим центроидом.
#
# **Shape-based distance.** Сдвигаем $y$ относительно $x$ на $s$ позиций (выпавшие точки заменяем нулями) и считаем
# кросс-корреляцию — скалярное произведение при этом сдвиге:
#
# $$\mathrm{CC}_s(x, y) = \sum_{t} x_{t+s}\, y_t, \qquad s = -(n-1), \dots, n-1.$$
#
# Нормируем на нормы рядов (получаем коэффициент в $[-1, 1]$, аналог корреляции) и берём лучший сдвиг:
#
# $$\mathrm{NCC}_s(x, y) = \frac{\mathrm{CC}_s(x, y)}{\lVert x\rVert \, \lVert y\rVert}, \qquad
# \mathrm{SBD}(x, y) = 1 - \max_s \mathrm{NCC}_s(x, y) \in [0, 2].$$
#
# SBD = 0 — ряды совпадают с точностью до сдвига и масштаба. В отличие от DTW, ряд сдвигается целиком,
# без локального растяжения. Все $2n-1$ кросс-корреляций сразу считаются через FFT
# ($\mathrm{CC}(x, y) = \mathcal{F}^{-1}\{\mathcal{F}(x) \cdot \overline{\mathcal{F}(y)}\}$) за $O(n \log n)$
# против $O(n^2)$ у DTW без окна.
#
# **Shape extraction (центроид).** Каждый ряд кластера сначала выравниваем по оптимальному сдвигу к текущему
# центроиду. Затем ищем центроид, максимально коррелирующий со всеми выровненными рядами $x_i$:
#
# $$c^* = \arg\max_{c} \frac{\sum_{x_i \in C_k} \left(x_i^\top Q c\right)^2}{c^\top c}
# = \arg\max_{c} \frac{c^\top M c}{c^\top c}, \qquad
# M = Q^\top S\, Q,\;\; S = \sum_{x_i \in C_k} x_i x_i^\top,\;\; Q = I - \tfrac{1}{n}\mathbf{1}\mathbf{1}^\top,$$
#
# где $Q$ центрирует вектор (центроид должен быть z-нормализован, как и ряды). Максимум отношения Рэлея —
# собственный вектор $M$ с наибольшим собственным значением.

# %%
start = time.perf_counter()
kshape = KShape(n_clusters=K, n_init=5, random_state=SEED).fit(X)
evaluate("k-Shape", kshape.labels_, time.perf_counter() - start)
plot_clusters(X, kshape.labels_, kshape.cluster_centres_[:, 0], "k-Shape")

# %% [markdown]
# ## 6. Иерархическая кластеризация по матрице DTW
#
# Агломеративная кластеризация начинает с $N$ одноэлементных кластеров и на каждом шаге сливает два ближайших,
# пока не останется один. История слияний — **дендрограмма**: высота слияния — расстояние между слитыми кластерами.
# Разрез дендрограммы на нужной высоте (или на заданное число кластеров, `criterion="maxclust"`) даёт разбиение.
#
# «Расстояние между кластерами» $A$ и $B$ задаётся **связью** (linkage) через попарные расстояния объектов:
#
# | Связь | $d(A, B)$ | Свойства |
# |---|---|---|
# | single | $\min_{a \in A, b \in B} d(a, b)$ | цепочки, вытянутые кластеры |
# | complete | $\max_{a \in A, b \in B} d(a, b)$ | компактные кластеры, чувствительна к выбросам |
# | average (UPGMA) | $\frac{1}{\lvert A\rvert \lvert B\rvert}\sum_{a \in A}\sum_{b \in B} d(a, b)$ | компромисс |
# | ward | рост внутрикластерной суммы квадратов при слиянии: $\frac{\lvert A\rvert \lvert B\rvert}{\lvert A\rvert + \lvert B\rvert}\lVert \bar a - \bar b\rVert^2$ | кластеры близких размеров; формально — для евклида |
#
# Все связи, кроме ward, работают с любой матрицей расстояний — ни центроиды, ни сами ряды не нужны. Поэтому
# матрицу DTW считаем один раз ($N(N-1)/2$ расстояний) и переиспользуем: дендрограмма, разрезы на любое число
# кластеров, silhouette. Для большого числа рядов это основной способ использовать DTW.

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
# Другой путь — отобразить ряд в вектор признаков $\phi(x) \in \mathbb{R}^{p}$ и кластеризовать векторы обычными
# методами с евклидовым расстоянием $d(x, y) = \lVert \phi(x) - \phi(y) \rVert$. catch22 — 22 признака
# (автокорреляции, распределение значений, длины серий, ...). Сдвиги во времени на большинство из них не влияют,
# и ряды могут быть разной длины: $p$ фиксировано.
#
# Признаки имеют разные масштабы, поэтому перед k-means их стандартизуем (`StandardScaler`): иначе расстояние
# определяют признаки с наибольшим разбросом. Константные ряды дают `NaN` в части признаков — заменяем на 0.
#
# Для картинки проецируем 22-мерные векторы на 2 главные компоненты (PCA) — направления наибольшей дисперсии.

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
# SOM (Kohonen) — решётка узлов $r \in \{1..R\} \times \{1..C\}$, у каждого свой вектор-прототип $w_r$ той же длины,
# что ряд. Обучение — по одному ряду за шаг $t$:
#
# 1. **победитель** (best matching unit) — ближайший прототип: $r^* = \arg\min_r \lVert x - w_r \rVert$;
# 2. **обновление** — все прототипы подтягиваются к $x$, тем сильнее, чем ближе узел к победителю **на решётке**:
#
# $$w_r \leftarrow w_r + \eta(t)\, h_{r, r^*}(t)\, (x - w_r), \qquad
# h_{r, r^*}(t) = \exp\left(-\frac{\lVert \mathrm{pos}_r - \mathrm{pos}_{r^*}\rVert^2}{2\sigma(t)^2}\right).$$
#
# $\mathrm{pos}_r$ — координаты узла на решётке (не в пространстве рядов), $h$ — гауссово соседство. Шаг $\eta(t)$
# и радиус $\sigma(t)$ со временем уменьшаются (в minisom по умолчанию $\eta(t) = \eta_0 / (1 + 2t/T)$, так же
# $\sigma(t)$): в начале решётка грубо раскладывается по данным, в конце узлы почти независимо подстраиваются под свои
# ряды. Если бы обновлялся только победитель, получился бы онлайн-k-means; соседство заставляет соседние узлы
# хранить похожие прототипы, и решётка становится двумерной картой всего множества рядов.
#
# `pca_weights_init` раскладывает начальные прототипы по плоскости двух первых главных компонент — обучение
# стабильнее, чем со случайной инициализацией.
#
# Узлов обычно больше, чем кластеров: каждый узел — микрокластер. Чтобы получить K кластеров, прототипы узлов
# кластеризуют ещё раз (здесь — k-means), и каждый ряд получает кластер своего узла-победителя.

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
# Representation learning: нейросеть сжимает ряд в латентный вектор, k-means работает в латентном пространстве.
# Типичная схема — автоэнкодер: энкодер $f_\theta$ (свёрточная сеть, FCN/ResNet) переводит ряд в вектор
# $z = f_\theta(x) \in \mathbb{R}^{d}$, $d \ll n$, декодер $g_\psi$ восстанавливает ряд, обучение — на ошибку
# реконструкции
#
# $$\min_{\theta, \psi} \sum_{i} \lVert x_i - g_\psi(f_\theta(x_i)) \rVert^2.$$
#
# После обучения k-means кластеризует $z_i = f_\theta(x_i)$. Более сложные методы (DEC, DTC) дообучают энкодер
# совместно с кластеризацией, добавляя к реконструкции штраф за «размытость» назначения кластеров.
# В aeon такие кластеризаторы лежат в `aeon.clustering.deep_learning` (нужен `tensorflow`):
#
# ```python
# from aeon.clustering import TimeSeriesKMeans
# from aeon.clustering.deep_learning import AEFCNClusterer
#
# model = AEFCNClusterer(estimator=TimeSeriesKMeans(n_clusters=4, distance="euclidean"), n_epochs=100)
# labels = model.fit_predict(X)
# ```
