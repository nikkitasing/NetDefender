from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.utils.config import DATA_PROCESSED_DIR, DEFAULT_RANDOM_STATE, DEFAULT_TEST_SIZE
from src.utils.logging_utils import get_logger


logger = get_logger(__name__)


def basic_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(axis=1, how="all")
    df = df.replace([float("inf"), float("-inf")], pd.NA)
    df = df.dropna(axis=0, how="any")
    nunique = df.nunique()
    constant_cols = nunique[nunique <= 1].index.tolist()
    if constant_cols:
        logger.info("Dropping %d constant/near-constant columns", len(constant_cols))
        df = df.drop(columns=constant_cols)
    return df


def simple_binary_label(df: pd.DataFrame, label_col: str = "Label") -> pd.DataFrame:
    # Handle CICIDS2017 quirk: label column may include leading/trailing spaces
    if label_col not in df.columns:
        # try to find a column that matches label_col when stripped
        stripped_map = {c.strip(): c for c in df.columns}
        if label_col in stripped_map:
            label_col = stripped_map[label_col]
        else:
            raise KeyError(f"Label column '{label_col}' not found in DataFrame")
    df = df.copy()
    df["binary_label"] = (df[label_col].astype(str).str.strip() != "BENIGN").astype(int)
    return df


def train_val_test_split(
    df: pd.DataFrame,
    target_col: str,
    test_size: float | None = None,
    val_size: float = 0.1,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    test_size = test_size or DEFAULT_TEST_SIZE
    train_df, temp_df = train_test_split(
        df,
        test_size=test_size + val_size,
        stratify=df[target_col],
        random_state=random_state,
    )
    relative_val_size = val_size / (test_size + val_size)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=1 - relative_val_size,
        stratify=temp_df[target_col],
        random_state=random_state,
    )
    return train_df, val_df, test_df


def scale_numeric_features(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, target_col: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, StandardScaler]:
    feature_cols = [c for c in train_df.columns if c != target_col and pd.api.types.is_numeric_dtype(train_df[c])]
    scaler = StandardScaler()
    scaler.fit(train_df[feature_cols])
    train_df_scaled = train_df.copy()
    val_df_scaled = val_df.copy()
    test_df_scaled = test_df.copy()
    train_df_scaled[feature_cols] = scaler.transform(train_df[feature_cols])
    val_df_scaled[feature_cols] = scaler.transform(val_df[feature_cols])
    test_df_scaled[feature_cols] = scaler.transform(test_df[feature_cols])
    return train_df_scaled, val_df_scaled, test_df_scaled, scaler


def save_processed_dataset(df: pd.DataFrame, name: str = "cicids2017_basic.parquet") -> Path:
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DATA_PROCESSED_DIR / name
    df.to_parquet(out_path, index=False)
    logger.info("Saved processed dataset to %s", out_path)
    return out_path
