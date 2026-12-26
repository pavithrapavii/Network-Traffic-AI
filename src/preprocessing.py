import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

from config import (
    NORMALIZED_FEATURES_CSV,
    SCALER_PATH,
    LABEL_ENCODER_PATH,
    FEATURE_CONFIG_PATH,
    RANDOM_SEED,
)
from src.data_loader import detect_label_column
from src.data_cleaning import clean_dataframe, select_numeric_features


def preprocess_and_split(
    df: pd.DataFrame,
    label_col: Optional[str] = None,
    held_out_classes: Optional[List[str]] = None,
    test_size: float = 0.2,
    val_size: float = 0.15,
    save_artifacts: bool = True,
) -> Dict:
    """
    Leakage-free preprocessing for open-world classification.
    Fits StandardScaler strictly on known training split.
    """
    if label_col is None:
        label_col = detect_label_column(df)

    df_clean, clean_report = clean_dataframe(df, label_col=label_col)
    feature_cols = select_numeric_features(df_clean, label_col=label_col)
    if not feature_cols:
        raise ValueError("No valid non-constant numeric feature columns found.")

    held_out_set = set(held_out_classes or [])
    labels_all = df_clean[label_col].astype(str)

    known_mask = ~labels_all.isin(held_out_set)
    df_known = df_clean[known_mask].reset_index(drop=True)
    df_unknown = df_clean[~known_mask].reset_index(drop=True)

    X_known_raw = df_known[feature_cols].to_numpy(dtype=np.float32)
    y_known_str = df_known[label_col].astype(str).to_numpy()

    le = LabelEncoder()
    y_known = le.fit_transform(y_known_str)

    stratify_y = y_known if len(np.unique(y_known)) > 1 and np.min(np.bincount(y_known)) >= 3 else None
    X_train_val, X_test_known, y_train_val, y_test_known = train_test_split(
        X_known_raw, y_known, test_size=test_size, random_state=RANDOM_SEED, stratify=stratify_y
    )

    stratify_tv = y_train_val if len(np.unique(y_train_val)) > 1 and np.min(np.bincount(y_train_val)) >= 2 else None
    val_ratio = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=val_ratio, random_state=RANDOM_SEED, stratify=stratify_tv
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)
    X_test_known = scaler.transform(X_test_known).astype(np.float32)

    if len(df_unknown) > 0:
        X_test_unknown = scaler.transform(df_unknown[feature_cols].to_numpy(dtype=np.float32)).astype(np.float32)
        y_test_unknown_str = df_unknown[label_col].astype(str).to_numpy()
    else:
        X_test_unknown = np.empty((0, len(feature_cols)), dtype=np.float32)
        y_test_unknown_str = np.array([], dtype=str)

    if save_artifacts:
        joblib.dump(scaler, SCALER_PATH)
        joblib.dump(le, LABEL_ENCODER_PATH)
        with open(FEATURE_CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump({
                "feature_cols": feature_cols,
                "label_col": label_col,
                "known_classes": le.classes_.tolist(),
                "held_out_classes": sorted(list(held_out_set)),
                "clean_report": clean_report,
            }, f, indent=2)

        # Save Normalized_Feature.csv matching architecture diagram
        norm_df = pd.DataFrame(X_train, columns=feature_cols)
        norm_df["Label"] = le.inverse_transform(y_train)
        norm_df.to_csv(NORMALIZED_FEATURES_CSV, index=False)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test_known": X_test_known,
        "y_test_known": y_test_known,
        "X_test_unknown": X_test_unknown,
        "y_test_unknown_str": y_test_unknown_str,
        "feature_cols": feature_cols,
        "label_encoder": le,
        "scaler": scaler,
        "clean_report": clean_report,
    }


def transform_for_inference(df: pd.DataFrame) -> Tuple[np.ndarray, List[str], pd.DataFrame]:
    scaler = joblib.load(SCALER_PATH)
    with open(FEATURE_CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    feature_cols = cfg["feature_cols"]
    df_clean, _ = clean_dataframe(df, label_col=cfg.get("label_col"), drop_duplicates=False)

    for col in feature_cols:
        if col not in df_clean.columns:
            df_clean[col] = 0.0

    X = scaler.transform(df_clean[feature_cols].to_numpy(dtype=np.float32)).astype(np.float32)
    return X, feature_cols, df_clean
