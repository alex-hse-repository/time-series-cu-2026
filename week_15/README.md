# Занятие 15. AutoML и кластеризация временных рядов

- **Часть 1** — AutoML для временных рядов: как библиотеки-«одностопные магазины» берут на себя перебор моделей и настройку гиперпараметров. AutoTS и PyCaret, FEDOT и Amazon Forecast — генетические алгоритмы, композиция конвейеров и сколько это стоит; AutoGluon — контейнер `TimeSeriesDataFrame`, пресеты качества, ручной подбор моделей и гиперпараметров
- **Часть 2** — кластеризация временных рядов как способ улучшить прогноз. Что такое кластеризация и как перейти от ряда к точке: SOM, K-Means с DTW и без, проклятие размерности и PCA на данных розничных продаж; затем на конкурсе ASHRAE — кластеризация на основе признаков (`tsfresh`), эластичного расстояния (DTW) и сравнение одномерных и многомерных моделей `skforecast`

---

## Ноутбуки

### Часть 1. AutoML

| № | Ноутбук | Colab |
|---|---------|-------|
| 15.3 | [Различные реализации AutoTS: AutoTS, PyCaret, FEDOT, Amazon Forecast](part_1/AutoTS.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alex-hse-repository/time-series-cu-2026/blob/main/week_15/part_1/AutoTS.ipynb) |
| 15.4 | [AutoGluon Time Series](part_1/AutoGluon.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alex-hse-repository/time-series-cu-2026/blob/main/week_15/part_1/AutoGluon.ipynb) |

### Часть 2. Кластеризация временных рядов

| № | Ноутбук | Colab |
|---|---------|-------|
| введ. | [Введение в кластеризацию временных рядов: SOM, K-Means, DTW, PCA](part_2/introduction-to-time-series-clustering.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alex-hse-repository/time-series-cu-2026/blob/main/week_15/part_2/introduction-to-time-series-clustering.ipynb) |
| 15.5 | [Кластеризация временных рядов для улучшения качества прогнозирования](part_2/Clustering%20Time%20Series%20to%20Improve%20Forecasting%20Models.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alex-hse-repository/time-series-cu-2026/blob/main/week_15/part_2/Clustering%20Time%20Series%20to%20Improve%20Forecasting%20Models.ipynb) |