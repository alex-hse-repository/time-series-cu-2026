# Занятие 15. AutoML и кластеризация временных рядов

- **Часть 1** — AutoML для рядов. Каждый фреймворк разбираем по пяти вопросам: пространство поиска, валидация, стратегия поиска, бюджет, результат. AutoGluon — `TimeSeriesDataFrame`, пресеты, ручной выбор моделей и HPO, взвешенный ансамбль и предобученные модели (Chronos, Toto); LightAutoML — прогноз как табличная задача: нарезка окон, multi-output регрессия, локальные модели против глобальной; AutoTS — генетический поиск по шаблонам «модель + преобразования», своя метрика отбора, horizontal ensemble, переиспользование шаблонов и нестабильность поиска
- **Часть 2** — кластеризация рядов. Подходы на датасете Trace (UCR): евклидово расстояние и DTW с k-means, k-Shape, иерархическая кластеризация, признаки catch22, SOM; затем на ASHRAE — помогает ли кластеризация прогнозу: локальные модели, модели на группу и одна глобальная модель, кластер как признак, парный бутстрап для проверки значимости; наконец паттерны внутри одного ряда с `stumpy`: matrix profile, мотивы, аномалии (discords), snippets и смена режимов (FLUSS)

---

## Ноутбуки

### Часть 1. AutoML

| № | Ноутбук | Colab |
|---|---------|-------|
| 15.1 | [AutoGluon-TimeSeries](part_1/15.1.%20AutoGluon-TimeSeries.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alex-hse-repository/time-series-cu-2026/blob/main/week_15/part_1/15.1.%20AutoGluon-TimeSeries.ipynb) |
| 15.2 | [LightAutoML: прогноз как табличная задача](part_1/15.2.%20LightAutoML.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alex-hse-repository/time-series-cu-2026/blob/main/week_15/part_1/15.2.%20LightAutoML.ipynb) |
| 15.3 | [AutoTS: генетический поиск по шаблонам](part_1/15.3.%20AutoTS.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alex-hse-repository/time-series-cu-2026/blob/main/week_15/part_1/15.3.%20AutoTS.ipynb) |

### Часть 2. Кластеризация временных рядов

| № | Ноутбук | Colab |
|---|---------|-------|
| 15.5 | [Подходы к кластеризации временных рядов](part_2/15.5.%20%D0%9F%D0%BE%D0%B4%D1%85%D0%BE%D0%B4%D1%8B%20%D0%BA%20%D0%BA%D0%BB%D0%B0%D1%81%D1%82%D0%B5%D1%80%D0%B8%D0%B7%D0%B0%D1%86%D0%B8%D0%B8%20%D0%B2%D1%80%D0%B5%D0%BC%D0%B5%D0%BD%D0%BD%D1%8B%D1%85%20%D1%80%D1%8F%D0%B4%D0%BE%D0%B2.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alex-hse-repository/time-series-cu-2026/blob/main/week_15/part_2/15.5.%20%D0%9F%D0%BE%D0%B4%D1%85%D0%BE%D0%B4%D1%8B%20%D0%BA%20%D0%BA%D0%BB%D0%B0%D1%81%D1%82%D0%B5%D1%80%D0%B8%D0%B7%D0%B0%D1%86%D0%B8%D0%B8%20%D0%B2%D1%80%D0%B5%D0%BC%D0%B5%D0%BD%D0%BD%D1%8B%D1%85%20%D1%80%D1%8F%D0%B4%D0%BE%D0%B2.ipynb) |
| 15.6 | [Кластеризация для улучшения прогноза](part_2/15.6.%20%D0%9A%D0%BB%D0%B0%D1%81%D1%82%D0%B5%D1%80%D0%B8%D0%B7%D0%B0%D1%86%D0%B8%D1%8F%20%D0%B4%D0%BB%D1%8F%20%D1%83%D0%BB%D1%83%D1%87%D1%88%D0%B5%D0%BD%D0%B8%D1%8F%20%D0%BF%D1%80%D0%BE%D0%B3%D0%BD%D0%BE%D0%B7%D0%B0.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alex-hse-repository/time-series-cu-2026/blob/main/week_15/part_2/15.6.%20%D0%9A%D0%BB%D0%B0%D1%81%D1%82%D0%B5%D1%80%D0%B8%D0%B7%D0%B0%D1%86%D0%B8%D1%8F%20%D0%B4%D0%BB%D1%8F%20%D1%83%D0%BB%D1%83%D1%87%D1%88%D0%B5%D0%BD%D0%B8%D1%8F%20%D0%BF%D1%80%D0%BE%D0%B3%D0%BD%D0%BE%D0%B7%D0%B0.ipynb) |
| 15.7 | [stumpy: паттерны внутри одного ряда](part_2/15.7.%20stumpy%20%E2%80%94%20%D0%BF%D0%B0%D1%82%D1%82%D0%B5%D1%80%D0%BD%D1%8B%20%D0%B2%D0%BD%D1%83%D1%82%D1%80%D0%B8%20%D0%BE%D0%B4%D0%BD%D0%BE%D0%B3%D0%BE%20%D1%80%D1%8F%D0%B4%D0%B0.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alex-hse-repository/time-series-cu-2026/blob/main/week_15/part_2/15.7.%20stumpy%20%E2%80%94%20%D0%BF%D0%B0%D1%82%D1%82%D0%B5%D1%80%D0%BD%D1%8B%20%D0%B2%D0%BD%D1%83%D1%82%D1%80%D0%B8%20%D0%BE%D0%B4%D0%BD%D0%BE%D0%B3%D0%BE%20%D1%80%D1%8F%D0%B4%D0%B0.ipynb) |
