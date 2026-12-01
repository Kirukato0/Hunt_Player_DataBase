from __future__ import annotations

import os
from typing import Iterable, List

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler


NUMERIC_COLUMNS = ["Bounties_on_Map", "Tokens_Extracted", "No_of_Kills", "No_of_Assists"]
CATEGORICAL_FILL = {
    "Month": "Unknown",
    "Time_of_Day": "Unknown",
    "Primary": "None",
    "Secondary": "None",
    "Engaged_with_Enemies": "Unknown",
}


def load_raw_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing values and fix dtypes."""
    df = df.copy()

    # Numeric imputation
    df["Bounties_on_Map"] = df["Bounties_on_Map"].fillna(df["Bounties_on_Map"].median())
    df["Tokens_Extracted"] = df["Tokens_Extracted"].fillna(0)
    df["No_of_Kills"] = df["No_of_Kills"].fillna(0)
    df["No_of_Assists"] = df["No_of_Assists"].fillna(0)

    # Categorical imputation
    for col, value in CATEGORICAL_FILL.items():
        if col in df.columns:
            df[col] = df[col].fillna(value)

    # Ensure numeric dtypes
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # Binary -> 0/1
    df["Survived_flag"] = df["Survived"].map({"Yes": 1, "No": 0}).fillna(0).astype(int)
    df["Event_flag"] = df["Event"].map({"Yes": 1, "No": 0}).fillna(0).astype(int)
    df["Engaged_flag"] = df["Engaged_with_Enemies"].map({"Yes": 1, "No": 0}).fillna(0).astype(int)

    return df


def normalize_minmax(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    scaler = MinMaxScaler()
    out[[f"{c}_minmax" for c in columns]] = scaler.fit_transform(out[list(columns)])
    return out


def normalize_zscore(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    scaler = StandardScaler()
    out[[f"{c}_zscore" for c in columns]] = scaler.fit_transform(out[list(columns)])
    return out


def normalize_robust(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    scaler = RobustScaler()
    out[[f"{c}_robust" for c in columns]] = scaler.fit_transform(out[list(columns)])
    return out


def build_dataset(path: str, columns: List[str] | None = None) -> pd.DataFrame:
    """Load CSV, clean it and add three normalization families."""
    columns = columns or NUMERIC_COLUMNS
    df = clean_data(load_raw_csv(path))
    df = normalize_minmax(df, columns)
    df = normalize_zscore(df, columns)
    df = normalize_robust(df, columns)
    return df


def dataset_summary(df: pd.DataFrame) -> dict:
    return {
        "shape": df.shape,
        "columns": list(df.columns),
        "numeric_describe": df[NUMERIC_COLUMNS].describe().to_dict(),
    }


if __name__ == "__main__":
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(here, "data", "Hunt_Data-Project1.csv")
    ds = build_dataset(csv_path)
    print(ds.shape)
    print(ds.head())
    print(ds[[c for c in ds.columns if c.endswith(("_minmax", "_zscore", "_robust"))]].describe().T.head())