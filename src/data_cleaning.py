import numpy as np
import pandas as pd
from typing import Tuple, List


def clean_dataframe(df: pd.DataFrame, label_col: str = None, drop_duplicates: bool = True) -> Tuple[pd.DataFrame, dict]:
    report = {
        "initial_rows": int(len(df)),
        "initial_cols": int(len(df.columns)),
    }
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    # Replace +/- infinity with NaN
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    if label_col and label_col in numeric_cols:
        numeric_cols.remove(label_col)

    inf_count = int(np.isinf(df[numeric_cols].to_numpy(dtype=np.float64, copy=False)).sum()) if numeric_cols else 0
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
    report["infinities_replaced"] = inf_count

    if drop_duplicates:
        before = len(df)
        df = df.drop_duplicates()
        report["duplicates_removed"] = int(before - len(df))
    else:
        report["duplicates_removed"] = 0

    missing_before = int(df[numeric_cols].isna().sum().sum()) if numeric_cols else 0
    for col in numeric_cols:
        median_val = df[col].median()
        if pd.isna(median_val):
            median_val = 0.0
        df[col] = df[col].fillna(median_val)
    report["missing_imputed"] = missing_before

    if label_col and label_col in df.columns:
        df[label_col] = df[label_col].astype(str).str.strip()
        df = df[df[label_col] != ""]

    report["final_rows"] = int(len(df))
    return df, report


def select_numeric_features(df: pd.DataFrame, label_col: str = None) -> List[str]:
    drop_candidates = {"Flow ID", "Source IP", "Destination IP", "Timestamp", "Src IP", "Dst IP", "id", "ID"}
    cols = []
    for c in df.columns:
        if c == label_col or c in drop_candidates:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            if df[c].nunique(dropna=True) > 1:
                cols.append(c)
    return cols
