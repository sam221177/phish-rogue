"""
Data Loading Utilities

Functions for loading raw and processed phishing website detection data.
"""

from pathlib import Path
from typing import Tuple, Optional

import pandas as pd
import numpy as np

from src.config import (
    RAW_DATA_PATH,
    TRAIN_DATA_PATH,
    TEST_DATA_PATH,
    VAL_UNSEEN_PATH,
    LABEL_CANDIDATES,
    LABEL_MAPPING,
)


def detect_label_column(df: pd.DataFrame) -> str:
    """
    Automatically detect the label column in a DataFrame.
    
    Searches through common label column names and falls back to
    heuristics based on unique value counts.
    
    Args:
        df: Input DataFrame
        
    Returns:
        Name of the detected label column
        
    Raises:
        ValueError: If no label column can be detected
    """
    # Check for known label column names
    for col in LABEL_CANDIDATES:
        if col in df.columns:
            return col
    
    # Fallback: check last column
    last_col = df.columns[-1]
    n_unique = df[last_col].nunique(dropna=True)
    if n_unique in (2, 3):
        return last_col
    
    # Fallback: find any column with 2-3 unique values
    for col in df.columns:
        n_unique = df[col].nunique(dropna=True)
        if n_unique in (2, 3):
            return col
    
    raise ValueError(
        f"Could not detect label column. "
        f"Please rename your label column to one of: {', '.join(LABEL_CANDIDATES)}"
    )


def load_raw_data(
    path: Optional[Path] = None,
    apply_mapping: bool = True
) -> Tuple[pd.DataFrame, pd.Series, str]:
    """
    Load the raw phishing dataset from CSV.
    
    Args:
        path: Path to the raw CSV file. Defaults to config RAW_DATA_PATH.
        apply_mapping: Whether to apply label mapping ({-1,0}→0, {1}→1)
        
    Returns:
        Tuple of (features DataFrame, labels Series, label column name)
        
    Raises:
        FileNotFoundError: If the data file doesn't exist
        ValueError: If label column cannot be detected or contains invalid values
    """
    if path is None:
        path = RAW_DATA_PATH
    
    if not path.exists():
        raise FileNotFoundError(
            f"Raw data file not found at {path}. "
            f"Please download the UCI Phishing Websites dataset and place it at {path}"
        )
    
    df = pd.read_csv(path)
    
    # Detect label column
    label_col = detect_label_column(df)
    
    # Separate features and labels
    X = df.drop(columns=[label_col])
    y = df[label_col].copy()
    
    # Convert labels to numeric
    y = pd.to_numeric(y, errors='coerce')
    if y.isna().any():
        raise ValueError(f"Label column '{label_col}' contains non-numeric values.")
    
    # Apply label mapping if requested
    if apply_mapping:
        y = y.replace(LABEL_MAPPING)
    
    # Ensure all features are numeric
    X = X.apply(pd.to_numeric, errors='coerce')
    X = X.fillna(0)  # UCI encoding should prevent NaN, but be safe
    
    return X, y, label_col


def load_split(
    path: Path,
    apply_mapping: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load a single processed data split (train, test, or val_unseen).
    
    Args:
        path: Path to the CSV file
        apply_mapping: Whether to apply label mapping (usually False for processed data)
        
    Returns:
        Tuple of (features array, labels array)
    """
    X, y, _ = load_raw_data(path, apply_mapping=apply_mapping)
    return X.values, y.values


def load_processed_splits(
    train_path: Optional[Path] = None,
    test_path: Optional[Path] = None,
    val_path: Optional[Path] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load all three processed data splits.
    
    Args:
        train_path: Path to training data. Defaults to config TRAIN_DATA_PATH.
        test_path: Path to test data. Defaults to config TEST_DATA_PATH.
        val_path: Path to unseen validation data. Defaults to config VAL_UNSEEN_PATH.
        
    Returns:
        Tuple of (X_train, y_train, X_test, y_test, X_val, y_val)
    """
    train_path = train_path or TRAIN_DATA_PATH
    test_path = test_path or TEST_DATA_PATH
    val_path = val_path or VAL_UNSEEN_PATH
    
    X_train, y_train = load_split(train_path)
    X_test, y_test = load_split(test_path)
    X_val, y_val = load_split(val_path)
    
    return X_train, y_train, X_test, y_test, X_val, y_val


def get_feature_names(path: Optional[Path] = None) -> list:
    """
    Get the list of feature names from the dataset.
    
    Args:
        path: Path to any data CSV file
        
    Returns:
        List of feature column names
    """
    if path is None:
        path = TRAIN_DATA_PATH if TRAIN_DATA_PATH.exists() else RAW_DATA_PATH
    
    df = pd.read_csv(path)
    label_col = detect_label_column(df)
    return [col for col in df.columns if col != label_col]


if __name__ == "__main__":
    # Quick test
    print("Testing data loading...")
    try:
        X, y, label_col = load_raw_data()
        print(f"Loaded raw data: X shape = {X.shape}, y shape = {y.shape}")
        print(f"Label column: {label_col}")
        print(f"Label distribution: {y.value_counts().to_dict()}")
    except FileNotFoundError as e:
        print(f"Note: {e}")
        print("This is expected if you haven't placed the dataset yet.")


