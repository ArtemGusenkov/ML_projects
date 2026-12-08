# Музыкальная рекомендательная система (Million Song Dataset)

Проект анализирует данные прослушиваний из Million Song Dataset:
считает топы и подборки на Spark, строит персональные рекомендации и похожие песни
на матричной факторизации ALS (библиотека implicit) 

## Возможности

| Функция | Что делает | Где |
| --- | --- | --- |
| `top 250` | топ-250 песен по числу прослушиваний | `tops_filter.py` |
| `top 100 <жанр>` | топ-100 песен внутри жанра | `tops_filter.py` |
| `collection_1 <слово>` | подборка из 50 песен, где слово встречается в тексте ≥ 5 раз | `collections_filter.py` |
| `collection_2 <слово>` | то же, но по 10 словам, ближайшим к заданному по GloVe-эмбеддингам | `collections_filter.py` |
| `recommends for user <id>` | персональные рекомендации пользователю | `recomender.py` |
| `recommends for song <id>` | похожие песни по латентным факторам | `recomender.py` |


## Структура проекта

```
main.py                 — основной скрипт для всех запросов
spark_conn.py           — создание и остановка SparkSession
tops_filter.py          — топ-250 и топ-100 по жанру 
collections_filter.py   — подборки по словам из текста песен
ml_pipeline.ipynb       — ноутбук с демонстрацией всех функций и precision@10
data/                   — данные, матрицы, модели
```


## Использование (CLI)


```bash
uv run main.py "top 250"
uv run main.py "top 100" rock
uv run main.py collection_1 love
uv run main.py collection_2 war
uv run main.py "recommends for user" b7815dbb206eb2831ce0fe040d0aa537e2e800f7
uv run main.py "recommends for song" SOWYSKH12AF72A303A
```


## Оценка качества

В ноутбуке `ml_pipeline.ipynb` считается precision@10 базовой ALS-модели

в последнем проходе precision@10 = 6%

