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
# # stumpy: паттерны внутри одного ряда
#
# До сих пор кластеризовали целые ряды. Часто нужно другое: найти повторяющиеся куски **одного** ряда, аномальные
# куски и смены режима. Инструмент для этого — **matrix profile** (библиотека `stumpy`).

# %%
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import stumpy
from lightgbm import LGBMRegressor
from numba import cuda
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.cluster import KMeans
from skforecast.datasets import fetch_dataset
from skforecast.model_selection import TimeSeriesFold, backtesting_forecaster
from skforecast.recursive import ForecasterRecursive

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
SEED = 0

# %% [markdown]
# ## 1. Данные
#
# Получасовое потребление электроэнергии штата Виктория (Австралия), 2012–2014, температура и флаг праздника.
# Индекс — время UTC (регулярная сетка без переводов часов); в таблицах показываем местное время.
# Основной разбор — на 2013 годе; окно `m = 48` — одни сутки.

# %%
data = fetch_dataset("vic_electricity", verbose=False)
demand = data["Demand"]
local_time = data.index.tz_localize("UTC").tz_convert("Australia/Melbourne").tz_localize(None)
year = demand.loc["2013-01-01":"2013-12-31"]
year_local = local_time[data.index.get_indexer(year.index)]  # местное время для точек 2013 года
T = year.to_numpy(dtype=float)
m = 48
print(f"{len(T)} точек, окно m={m}")

# %%
fig, axes = plt.subplots(2, 1, figsize=(14, 5))
year.plot(ax=axes[0], lw=0.4, title="2013 год")
year.loc["2013-06-03":"2013-06-16"].plot(ax=axes[1], lw=1, title="две недели июня")
plt.tight_layout()

# %% [markdown]
# ## 2. Почему не k-means по скользящим окнам
#
# Наивная идея: нарезать ряд окнами длины `m` с шагом 1 и кластеризовать окна. Keogh & Lin (2005) показали, что
# такая кластеризация бессмысленна: соседние окна почти совпадают, каждое значение ряда входит в `m` окон в разных
# позициях, и центроиды получаются гладкими сдвинутыми «синусоидами», почти не зависящими от данных.

# %%
windows = sliding_window_view(T, m)
windows = (windows - windows.mean(axis=1, keepdims=True)) / windows.std(axis=1, keepdims=True)
centers = KMeans(n_clusters=3, n_init=10, random_state=SEED).fit(windows).cluster_centers_

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(centers.T)
ax.set_title("Центроиды k-means по всем окнам длины 48");

# %% [markdown]
# Центроиды — фрагменты одной и той же волны, сдвинутые по фазе, а не разные типы суток.

# %% [markdown]
# ## 3. Matrix profile
#
# Для каждого окна $T_{i:i+m}$ считаем z-нормализованное евклидово расстояние до всех остальных окон и берём
# минимальное, исключая тривиальные совпадения — окна, перекрывающиеся с текущим (exclusion zone):
#
# - `P[i]` — расстояние до ближайшего соседа: маленькое → у окна есть «двойник», большое → окно уникально;
# - `I[i]` — индекс этого соседа.
#
# Наивно это $O(n^2 m)$; `stumpy.stump` (алгоритм STOMP) считает за $O(n^2)$ и параллелится на CPU через numba,
# `stumpy.gpu_stump` — на GPU.

# %%
start = time.perf_counter()
mp = stumpy.stump(T, m)
print(f"stump, CPU: {time.perf_counter() - start:.1f} с")
P, I = mp[:, 0].astype(float), mp[:, 1].astype(int)

fig, axes = plt.subplots(2, 1, figsize=(14, 5), sharex=True)
axes[0].plot(year.index, T, lw=0.4)
axes[0].set_title("ряд")
axes[1].plot(year.index[: len(P)], P, lw=0.6, color="C1")
axes[1].set_title("matrix profile P")
plt.tight_layout()

# %% [markdown]
# На GPU (в Colab — T4) тот же профиль на всех трёх годах:

# %%
if cuda.is_available():
    T_full = demand.to_numpy(dtype=float)
    start = time.perf_counter()
    stumpy.gpu_stump(T_full, m)
    print(f"gpu_stump, {len(T_full)} точек: {time.perf_counter() - start:.1f} с")
else:
    print("GPU недоступен")

# %% [markdown]
# ## 4. Мотивы
#
# Минимумы профиля — пары почти одинаковых окон. `stumpy.motifs` находит лучшую пару и все её достаточно близкие
# вхождения в ряд.

# %%
motif_distances, motif_indices = stumpy.motifs(T, P, max_motifs=1, max_matches=10)
matches = motif_indices[0]
pd.DataFrame(
    {"начало окна": year_local[matches], "день недели": year_local[matches].day_name(), "расстояние": motif_distances[0]}
).round(3)

# %%
fig, ax = plt.subplots(figsize=(8, 3))
for i in matches:
    ax.plot(T[i : i + m], alpha=0.7)
ax.set_title("Вхождения лучшего мотива (абсолютные значения)");

# %% [markdown]
# Все вхождения лучшего мотива — будние сутки в мае–июле (зима в Австралии).

# %% [markdown]
# Паттерн можно искать и явно: `stumpy.match` находит все окна, близкие к заданному запросу. Например, сутки
# 25 декабря (праздник):

# %%
query = demand[pd.to_datetime(data["Date"]) == "2013-12-25"].to_numpy(dtype=float)  # Date — местная дата
found = stumpy.match(query, T, max_matches=6)
found_idx = found[:, 1].astype(int)
pd.DataFrame(
    {"начало окна": year_local[found_idx], "день недели": year_local[found_idx].day_name(), "расстояние": found[:, 0].astype(float)}
).round(3)

# %%
fig, ax = plt.subplots(figsize=(8, 3))
for i in found_idx:
    ax.plot(T[i : i + m], alpha=0.7)
ax.set_title("Вхождения лучшего мотива (абсолютные значения)");

# %% [markdown]
# Ближайшие к Рождеству сутки — воскресенья.

# %% [markdown]
# ## 5. Аномалии (discords)
#
# Максимумы профиля — окна, у которых нет похожего соседа во всём ряду. Берём 5 непересекающихся и сверяем
# с флагом праздника из данных.

# %%
discords = []
for i in np.argsort(P)[::-1]:
    if all(abs(i - j) >= m for j in discords):
        discords.append(i)
    if len(discords) == 5:
        break

holiday = data["Holiday"].loc[year.index]
pd.DataFrame(
    {
        "начало окна": year_local[discords],
        "день недели": year_local[discords].day_name(),
        "P": P[discords],
        "праздник в окне": [holiday.iloc[i : i + m].any() for i in discords],
    }
).round(2)

# %%
fig, axes = plt.subplots(1, len(discords), figsize=(14, 2.6), sharey=True)
for ax, i in zip(axes, discords):
    ax.plot(T[i - m : i + 2 * m], color="grey", lw=0.8)
    ax.plot(range(m, 2 * m), T[i : i + m], color="red")
    ax.set_title(str(year_local[i].date()), fontsize=9)
plt.tight_layout()

# %% [markdown]
# Найденные аномалии: 5 ноября — праздник Melbourne Cup (флаг в данных), остальные — дни между Рождеством и
# Новым годом и выходные начала ноября и января. Флаг `Holiday` отмечает только официальные праздники, matrix profile
# находит и нетипичные дни без флага.

# %% [markdown]
# ## 6. Snippets: «правильная» кластеризация подпоследовательностей
#
# Snippets (Imani et al., 2018) — `k` окон, которые лучше всего «покрывают» ряд: каждое место ряда относится
# к тому snippet, на который оно больше похоже (по MPdist — расстоянию между наборами подпоследовательностей).
# Результат — типичные куски ряда, доля ряда, которую покрывает каждый, и разметка ряда по ним.
# Берём окно в неделю, `k = 3`.

# %%
week = 7 * m
snippets, snippet_idx, _, fractions, _, regimes = stumpy.snippets(T, m=week, k=3)
pd.DataFrame({"начало snippet": year_local[snippet_idx], "доля ряда": fractions}).round(3)

# %%
snippet_label = np.zeros(len(T), dtype=int)
for k, start, stop in regimes:
    snippet_label[start:stop] = k

fig, axes = plt.subplots(2, 1, figsize=(14, 5), gridspec_kw={"height_ratios": [2, 1]})
for k, snippet in enumerate(snippets):
    axes[0].plot(snippet, label=f"snippet {k}: неделя с {year_local[snippet_idx[k]].date()}", color=f"C{k}")
axes[0].legend()
axes[0].set_title("Snippets (недельные окна)")
axes[1].scatter(year.index, snippet_label, c=[f"C{k}" for k in snippet_label], s=1)
axes[1].set_yticks(range(len(snippets)))
axes[1].set_title("Ближайший snippet для каждой точки ряда")
plt.tight_layout()

# %% [markdown]
# ## 7. Режимы: FLUSS
#
# Индексы ближайших соседей `I` образуют «дуги» $i \to I[i]$. Внутри одного режима дуги короткие и остаются внутри
# режима; через границу режимов дуг проходит мало. Corrected arc curve (CAC) — нормированное число дуг над каждой
# точкой; её минимумы — границы режимов. `stumpy.fluss` по `I` возвращает CAC и `n_regimes - 1` границ.
#
# Используем недельное окно, чтобы различие будней и выходных не считалось сменой режима.

# %%
mp_week = stumpy.stump(T, week)
cac, boundaries = stumpy.fluss(mp_week[:, 1].astype(int), L=week, n_regimes=3)

fig, axes = plt.subplots(2, 1, figsize=(14, 5), sharex=True)
axes[0].plot(year.index, T, lw=0.4)
axes[1].plot(year.index[: len(cac)], cac, color="C1")
axes[1].set_title("Corrected arc curve")
for b in boundaries:
    for ax in axes:
        ax.axvline(year.index[b], color="red", ls="--")
plt.tight_layout()
print("границы:", [str(year_local[b].date()) for b in boundaries])

# %% [markdown]
# ### Помогает ли отрезать историю по границе режима?
#
# Прогноз на сутки вперёд (48 шагов) на декабрь 2014 года. Модель — `ForecasterRecursive` + LightGBM: лаги за
# последние сутки и значение неделю назад, час, день недели, температура, праздник. Сравниваем обучение
# на всей истории (2012 — ноябрь 2014) и только на истории после последней границы FLUSS, найденной по последним
# 12 месяцам train.

# %%
END_TRAIN = "2014-11-30 23:30"
y = demand.copy()
exog = pd.DataFrame(
    {
        "hour": y.index.hour + y.index.minute / 60,
        "dayofweek": y.index.dayofweek,
        "temperature": data["Temperature"],
        "holiday": data["Holiday"].astype(int),
    },
    index=y.index,
)

last_year = y.loc["2013-12-01":END_TRAIN]
mp_last = stumpy.stump(last_year.to_numpy(dtype=float), week)
_, b = stumpy.fluss(mp_last[:, 1].astype(int), L=week, n_regimes=3)
cut = last_year.index[max(b)]
print("последняя граница режима:", cut)

# %%
def backtest(start):
    forecaster = ForecasterRecursive(
        LGBMRegressor(n_estimators=500, learning_rate=0.05, random_state=SEED, verbose=-1),
        lags=list(range(1, m + 1)) + [week],
    )
    cv = TimeSeriesFold(steps=m, initial_train_size=END_TRAIN, refit=False, verbose=False)
    metric, _ = backtesting_forecaster(
        forecaster, y=y.loc[start:], exog=exog.loc[start:], cv=cv, metric="mean_absolute_error", show_progress=False
    )
    return metric.iloc[0, 0]


pd.Series(
    {
        f"вся история (c {y.index[0].date()})": backtest(y.index[0]),
        f"первая граница FLUSS (c {year_local[boundaries[0]].date()})": backtest(year_local[boundaries[0]]),
        f"после границы FLUSS (c {cut.date()})": backtest(cut),
    },
    name="MAE, декабрь 2014",
).round(1).to_frame()

# %% [markdown]
# Выводы:
#
# - k-means по скользящим окнам даёт сдвинутые синусоиды независимо от данных; для паттернов внутри ряда нужен
#   matrix profile. Один расчёт `stump` даёт мотивы (минимумы `P`), аномалии (максимумы `P`), а через `I` — режимы.
# - Границы FLUSS в 2013 году делят год на летнюю и зимнюю части (конец марта и начало октября).
# - Обрезка истории по последней границе здесь ухудшила прогноз (MAE 185 против 162). Граница сезонная: после
#   обрезки (с апреля 2014) в обучении нет прошлых летних периодов, а прогнозируем декабрь. Смена режима — не то же
#   самое, что устаревшие данные: отрезать историю имеет смысл при необратимом изменении, а не при сезонном.

# %% [markdown]
# ## Для самостоятельного изучения
#
# - `stumpy.stumpi` — инкрементальный matrix profile для потока: обновление при поступлении новой точки,
#   онлайн-поиск аномалий;
# - `stumpy.ostinato` — консенсус-мотив: паттерн, который есть во **всех** рядах набора (например, общий суточный
#   профиль у группы зданий);
# - `stumpy.aamp` — matrix profile без z-нормализации, когда важен уровень, а не только форма;
# - `stumpy.mstump` — многомерные ряды.
