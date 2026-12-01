from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.preprocessing import build_dataset, dataset_summary
from utils.database import build_database, connect, run_all
from model.train import train_model, feature_importance

DATA_CSV = os.path.join(ROOT, "data", "Hunt_Data-Project1.csv")
DATA_DB = os.path.join(ROOT, "data", "hunt.db")
PROCESSED_CSV = os.path.join(ROOT, "data", "hunt_dataset_normalized.csv")


def run_pipeline() -> dict:
    print("== 1. CSV -> датасэт с 3 типами нормализацией ==")
    ds = build_dataset(DATA_CSV)
    ds.to_csv(PROCESSED_CSV, index=False)
    print("Размеры датасэта:", ds.shape)
    print("Нормализованные столбцы:", [c for c in ds.columns if c.endswith(("_minmax", "_zscore", "_robust"))])

    print("\n== 2. Загрузка в SQLite (схема звезды) ==")
    build_database(DATA_DB, ds)
    conn = connect(DATA_DB)
    print("кол-во строк:", conn.execute("SELECT COUNT(*) FROM fact_hunt;").fetchone()[0])

    print("\n== 3. JOIN, GROUP BY и агрегаты ==")
    results = run_all(conn)
    for name, frame in results.items():
        print(f"\n--- {name} ({len(frame)} строк) ---")
        print(frame.head(8).to_string(index=False))
    conn.close()

    print("\n== 4. Тренировка модели ==")
    res = train_model(ds)
    print("Точность:", round(res["accuracy"], 4))
    print(feature_importance(res).head(8).to_string(index=False))

    return {"dataset": ds, "results": results, "model": res}


if __name__ == "__main__":
    run_pipeline()