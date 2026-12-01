from __future__ import annotations

import os
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


FEATURES = [
    "Bounties_on_Map",
    "Tokens_Extracted",
    "No_of_Kills",
    "No_of_Assists",
    "Bounties_on_Map_minmax",
    "No_of_Kills_minmax",
    "No_of_Assists_minmax",
    "Tokens_Extracted_minmax",
    "No_of_Kills_zscore",
    "No_of_Kills_robust",
]


def prepare_xy(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    cat = pd.get_dummies(df[["Teams", "Hunter", "Event"]], drop_first=True)
    X = pd.concat([df[FEATURES], cat], axis=1)
    y = df["Survived_flag"]
    return X, y


def train_model(df: pd.DataFrame, random_state: int = 42) -> Dict:
    X, y = prepare_xy(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=random_state, stratify=y
    )
    model = RandomForestClassifier(n_estimators=200, random_state=random_state)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    report = classification_report(y_test, pred, output_dict=True, zero_division=0)
    return {
        "model": model,
        "features": list(X.columns),
        "accuracy": float(accuracy_score(y_test, pred)),
        "report": report,
        "n_train": len(X_train),
        "n_test": len(X_test),
    }


def feature_importance(result: Dict) -> pd.DataFrame:
    model = result["model"]
    return pd.DataFrame(
        {"Признак": result["features"], "Важность": model.feature_importances_}
    ).sort_values("Важность", ascending=False)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from utils.preprocessing import build_dataset

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(here, "data", "Hunt_Data-Project1.csv")
    ds = build_dataset(csv_path)
    res = train_model(ds)
    print("Точность:", res["accuracy"])
    print(feature_importance(res).head(10).to_string(index=False))