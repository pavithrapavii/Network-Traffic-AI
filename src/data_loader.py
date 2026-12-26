import pandas as pd
from pathlib import Path
from typing import List, Tuple, Dict, Any


def load_csv(file_path: Path, sample_rows: int = None) -> pd.DataFrame:
    df = pd.read_csv(file_path, nrows=sample_rows, low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def load_dataset_folder(folder_path: Path, sample_per_file: int = None) -> pd.DataFrame:
    csv_files = sorted(folder_path.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {folder_path}")
    frames = [load_csv(f, sample_rows=sample_per_file) for f in csv_files]
    return pd.concat(frames, ignore_index=True)


def detect_label_column(df: pd.DataFrame) -> str:
    candidates = ["Label", "label", "class", "Class", "Target", "target", "Attack", "attack_cat"]
    for c in candidates:
        if c in df.columns:
            return c
    return df.columns[-1]


def inspect_dataframe(df: pd.DataFrame, label_col: str = None) -> Dict[str, Any]:
    if label_col is None:
        label_col = detect_label_column(df)
    num_cols = df.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = df.select_dtypes(exclude=["number"]).columns.tolist()
    missing_total = int(df.isna().sum().sum())
    dup_count = int(df.duplicated().sum())
    class_dist = {}
    if label_col in df.columns:
        class_dist = {str(k): int(v) for k, v in df[label_col].astype(str).value_counts().head(30).items()}
    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "label_column": label_col,
        "numeric_columns": len(num_cols),
        "categorical_columns": len(cat_cols),
        "missing_values": missing_total,
        "duplicate_rows": dup_count,
        "class_distribution": class_dist,
    }
