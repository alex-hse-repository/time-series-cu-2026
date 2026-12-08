# Занятие 14. Соревнования по прогнозированию

- **Часть 1** — от сделок к рядам: разбираем три соревнования по прогнозу спроса. Rossmann — почему перемешанный CV врёт и откуда множитель 0.985; Web Traffic — как медиана за 8 недель почти догнала победителя и как SMAPE наказывает за нули; Сибур — как из таблицы сделок собрать ряды, поставить бэктест и победить с сотней сидов
- **Часть 2** — сколько стоит сложность: M4 — что даёт OWA и почему победитель считался 5.6 суток; M5 — уровни, Tweedie-лосс и иерархическое согласование; VN1 — фундаментальные модели против статистики на честном протоколе двух фаз

Данные всех соревнований ноутбуки скачивают сами. Для Rossmann, Web Traffic и M5 нужен доступ к Kaggle: примите правила соревнования и добавьте в Colab секреты `KAGGLE_USERNAME` и `KAGGLE_KEY` (подробности — в разделе «Подготовка» соответствующего ноутбука). В M4, M5 и VN1 обучаются нейросети: включите GPU (**Runtime → Change runtime type → T4 GPU**).

[Meta Kaggle](https://www.kaggle.com/datasets/kaggle/meta-kaggle) -- регулярно обновляющийся датасет со всеми метаданными kaggle(формулировки задач/дискуссии/...), полезно для изучения контекста сорвенований агентами
---

## Ноутбуки

### Часть 1. Rossmann, Web Traffic, Сибур

| № | Ноутбук | Colab |
|---|---------|-------|
| 14.1 | [Rossmann: перемешанный CV и множитель 0.985](week_14/part_1/14.1.%20Rossmann%20%E2%80%94%20%D0%BF%D0%B5%D1%80%D0%B5%D0%BC%D0%B5%D1%88%D0%B0%D0%BD%D0%BD%D1%8B%D0%B9%20CV%20%D0%B8%20%D0%BC%D0%BD%D0%BE%D0%B6%D0%B8%D1%82%D0%B5%D0%BB%D1%8C%200.985.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alex-hse-repository/time-series-cu-2026/blob/main/week_14/part_1/14.1.%20Rossmann%20%E2%80%94%20%D0%BF%D0%B5%D1%80%D0%B5%D0%BC%D0%B5%D1%88%D0%B0%D0%BD%D0%BD%D1%8B%D0%B9%20CV%20%D0%B8%20%D0%BC%D0%BD%D0%BE%D0%B6%D0%B8%D1%82%D0%B5%D0%BB%D1%8C%200.985.ipynb) |
| 14.2 | [Web Traffic: медиана, которую трудно побить](week_14/part_1/14.2.%20Web%20Traffic%20%E2%80%94%20%D0%BC%D0%B5%D0%B4%D0%B8%D0%B0%D0%BD%D0%B0%2C%20%D0%BA%D0%BE%D1%82%D0%BE%D1%80%D1%83%D1%8E%20%D1%82%D1%80%D1%83%D0%B4%D0%BD%D0%BE%20%D0%BF%D0%BE%D0%B1%D0%B8%D1%82%D1%8C.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alex-hse-repository/time-series-cu-2026/blob/main/week_14/part_1/14.2.%20Web%20Traffic%20%E2%80%94%20%D0%BC%D0%B5%D0%B4%D0%B8%D0%B0%D0%BD%D0%B0%2C%20%D0%BA%D0%BE%D1%82%D0%BE%D1%80%D1%83%D1%8E%20%D1%82%D1%80%D1%83%D0%B4%D0%BD%D0%BE%20%D0%BF%D0%BE%D0%B1%D0%B8%D1%82%D1%8C.ipynb) |
| 14.3 | [Сибур: от сделок к рядам](week_14/part_1/14.3.%20%D0%A1%D0%B8%D0%B1%D1%83%D1%80%20%E2%80%94%20%D0%BE%D1%82%20%D1%81%D0%B4%D0%B5%D0%BB%D0%BE%D0%BA%20%D0%BA%20%D1%80%D1%8F%D0%B4%D0%B0%D0%BC.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alex-hse-repository/time-series-cu-2026/blob/main/week_14/part_1/14.3.%20%D0%A1%D0%B8%D0%B1%D1%83%D1%80%20%E2%80%94%20%D0%BE%D1%82%20%D1%81%D0%B4%D0%B5%D0%BB%D0%BE%D0%BA%20%D0%BA%20%D1%80%D1%8F%D0%B4%D0%B0%D0%BC.ipynb) |

### Часть 2. M4, M5, VN1

| № | Ноутбук | Colab |
|---|---------|-------|
| 14.4 | [M4: сколько стоит сложность](week_14/part_2/14.4.%20M4%20%E2%80%94%20%D1%81%D0%BA%D0%BE%D0%BB%D1%8C%D0%BA%D0%BE%20%D1%81%D1%82%D0%BE%D0%B8%D1%82%20%D1%81%D0%BB%D0%BE%D0%B6%D0%BD%D0%BE%D1%81%D1%82%D1%8C.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alex-hse-repository/time-series-cu-2026/blob/main/week_14/part_2/14.4.%20M4%20%E2%80%94%20%D1%81%D0%BA%D0%BE%D0%BB%D1%8C%D0%BA%D0%BE%20%D1%81%D1%82%D0%BE%D0%B8%D1%82%20%D1%81%D0%BB%D0%BE%D0%B6%D0%BD%D0%BE%D1%81%D1%82%D1%8C.ipynb) |
| 14.5 | [M5: уровни, Tweedie и иерархия](week_14/part_2/14.5.%20M5%20%E2%80%94%20%D1%83%D1%80%D0%BE%D0%B2%D0%BD%D0%B8%2C%20Tweedie%20%D0%B8%20%D0%B8%D0%B5%D1%80%D0%B0%D1%80%D1%85%D0%B8%D1%8F.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alex-hse-repository/time-series-cu-2026/blob/main/week_14/part_2/14.5.%20M5%20%E2%80%94%20%D1%83%D1%80%D0%BE%D0%B2%D0%BD%D0%B8%2C%20Tweedie%20%D0%B8%20%D0%B8%D0%B5%D1%80%D0%B0%D1%80%D1%85%D0%B8%D1%8F.ipynb) |
| 14.6 | [VN1: фундаментальные модели против статистики](week_14/part_2/14.6.%20VN1%20%E2%80%94%20%D1%84%D1%83%D0%BD%D0%B4%D0%B0%D0%BC%D0%B5%D0%BD%D1%82%D0%B0%D0%BB%D1%8C%D0%BD%D1%8B%D0%B5%20%D0%BC%D0%BE%D0%B4%D0%B5%D0%BB%D0%B8%20%D0%BF%D1%80%D0%BE%D1%82%D0%B8%D0%B2%20%D1%81%D1%82%D0%B0%D1%82%D0%B8%D1%81%D1%82%D0%B8%D0%BA%D0%B8.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alex-hse-repository/time-series-cu-2026/blob/main/week_14/part_2/14.6.%20VN1%20%E2%80%94%20%D1%84%D1%83%D0%BD%D0%B4%D0%B0%D0%BC%D0%B5%D0%BD%D1%82%D0%B0%D0%BB%D1%8C%D0%BD%D1%8B%D0%B5%20%D0%BC%D0%BE%D0%B4%D0%B5%D0%BB%D0%B8%20%D0%BF%D1%80%D0%BE%D1%82%D0%B8%D0%B2%20%D1%81%D1%82%D0%B0%D1%82%D0%B8%D1%81%D1%82%D0%B8%D0%BA%D0%B8.ipynb) |