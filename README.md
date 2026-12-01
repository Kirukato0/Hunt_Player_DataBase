# Hunt Data Project

Пайплайн, превращающий `data/Hunt_Data-Project1.csv` в:

1. Чистый датасэт с 3 типами нормализацией (Min-Max, Z-score, Robust) по номерным признакам.
2. SQLite-схема звезды с JOINs, GROUP BY и агрегатами.
3. Модель, обученная на нормализованных признаках.

## Репозиторий


/data/Hunt_Data-Project1.csv
/utils/preprocessing.py   # CSV -> датасэт + 3 нормализации
/utils/database.py        # SQLite-схема звезды + joins, group by и агрегаты
/model/train.py           # тренировка модели
app.py                    # точка входа

## Запуск

python app.py

