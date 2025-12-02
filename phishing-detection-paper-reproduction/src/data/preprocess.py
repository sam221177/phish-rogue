"""
Data Preprocessing Utilities

Functions for scaling features and preparing data for model training.
"""

from typing import Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from src.config import LABEL_MAPPING


def apply_label_mapping(
    y: np.ndarray,
    mapping: Optional[dict] = None
) -> np.ndarray:
    """
    Apply label mapping to convert multi-class labels to binary.
    
    Default mapping: {-1, 0} → 0 (phishing), {1} → 1 (legitimate)
    
    Args:
        y: Array of original labels
        mapping: Custom mapping dictionary. Defaults to config LABEL_MAPPING.
        
    Returns:
        Array of mapped binary labels
    """
    if mapping is None:
        mapping = LABEL_MAPPING
    
    y_mapped = np.array([mapping.get(label, label) for label in y])
    return y_mapped


def create_minmax_scaler() -> MinMaxScaler:
    """
    Create a MinMaxScaler instance for feature normalization.
    
    Scales features to the [0, 1] range as specified in the original paper.
    
    Returns:
        Configured MinMaxScaler instance
    """
    return MinMaxScaler(feature_range=(0, 1))


def scale_features(
    X_train: np.ndarray,
    X_test: Optional[np.ndarray] = None,
    X_val: Optional[np.ndarray] = None,
    scaler: Optional[MinMaxScaler] = None
) -> Tuple[np.ndarray, ...]:
    """
    Scale features using MinMaxScaler.
    
    Important: The scaler is fit ONLY on training data to prevent data leakage.
    
    Args:
        X_train: Training features to fit and transform
        X_test: Test features to transform (optional)
        X_val: Validation features to transform (optional)
        scaler: Pre-fitted scaler. If None, creates and fits a new one.
        
    Returns:
        Tuple of scaled arrays in same order as inputs.
        Also returns the fitted scaler as the last element.
    """
    if scaler is None:
        scaler = create_minmax_scaler()
        X_train_scaled = scaler.fit_transform(X_train)
    else:
        X_train_scaled = scaler.transform(X_train)
    
    results = [X_train_scaled]
    
    if X_test is not None:
        X_test_scaled = scaler.transform(X_test)
        results.append(X_test_scaled)
    
    if X_val is not None:
        X_val_scaled = scaler.transform(X_val)
        results.append(X_val_scaled)
    
    results.append(scaler)
    
    return tuple(results)


def scale_features_cv(
    X_train_fold: np.ndarray,
    X_val_fold: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, MinMaxScaler]:
    """
    Scale features for a single cross-validation fold.
    
    Fits scaler on training fold only, then transforms both folds.
    
    Args:
        X_train_fold: Training features for this CV fold
        X_val_fold: Validation features for this CV fold
        
    Returns:
        Tuple of (scaled_train, scaled_val, fitted_scaler)
    """
    scaler = create_minmax_scaler()
    X_train_scaled = scaler.fit_transform(X_train_fold)
    X_val_scaled = scaler.transform(X_val_fold)
    
    return X_train_scaled, X_val_scaled, scaler


def validate_features(X: np.ndarray) -> Tuple[bool, str]:
    """
    Validate feature array for common issues.
    
    Args:
        X: Feature array to validate
        
    Returns:
        Tuple of (is_valid, message)
    """
    if X is None or len(X) == 0:
        return False, "Empty feature array"
    
    if np.isnan(X).any():
        nan_count = np.isnan(X).sum()
        return False, f"Contains {nan_count} NaN values"
    
    if np.isinf(X).any():
        inf_count = np.isinf(X).sum()
        return False, f"Contains {inf_count} infinite values"
    
    return True, "Valid"


def validate_labels(y: np.ndarray) -> Tuple[bool, str]:
    """
    Validate label array for binary classification.
    
    Args:
        y: Label array to validate
        
    Returns:
        Tuple of (is_valid, message)
    """
    if y is None or len(y) == 0:
        return False, "Empty label array"
    
    unique_labels = np.unique(y)
    
    if len(unique_labels) != 2:
        return False, f"Expected 2 classes, got {len(unique_labels)}: {unique_labels}"
    
    expected = {0, 1}
    actual = set(unique_labels)
    
    if actual != expected:
        return False, f"Expected labels {expected}, got {actual}"
    
    return True, "Valid binary labels"


def get_class_distribution(y: np.ndarray) -> dict:
    """
    Get the class distribution of labels.
    
    Args:
        y: Label array
        
    Returns:
        Dictionary with class counts and percentages
    """
    unique, counts = np.unique(y, return_counts=True)
    total = len(y)
    
    distribution = {}
    for label, count in zip(unique, counts):
        label_name = "legitimate" if label == 1 else "phishing"
        distribution[label_name] = {
            "label": int(label),
            "count": int(count),
            "percentage": round(100 * count / total, 2)
        }
    
    return distribution


if __name__ == "__main__":
    # Quick test with dummy data
    print("Testing preprocessing functions...")
    
    # Create dummy data
    X_dummy = np.random.rand(100, 30) * 10 - 5  # Features in [-5, 5]
    y_dummy = np.random.choice([-1, 0, 1], size=100)
    
    # Test label mapping
    y_mapped = apply_label_mapping(y_dummy)
    print(f"Original labels: {np.unique(y_dummy)}")
    print(f"Mapped labels: {np.unique(y_mapped)}")
    
    # Test scaling
    X_train = X_dummy[:80]
    X_test = X_dummy[80:]
    
    X_train_s, X_test_s, scaler = scale_features(X_train, X_test)
    print(f"Scaled train range: [{X_train_s.min():.4f}, {X_train_s.max():.4f}]")
    print(f"Scaled test range: [{X_test_s.min():.4f}, {X_test_s.max():.4f}]")
    
    # Test validation
    is_valid, msg = validate_features(X_train_s)
    print(f"Feature validation: {is_valid} - {msg}")
    
    is_valid, msg = validate_labels(y_mapped[:80])
    print(f"Label validation: {is_valid} - {msg}")
    
    # Test class distribution
    dist = get_class_distribution(y_mapped)
    print(f"Class distribution: {dist}")


