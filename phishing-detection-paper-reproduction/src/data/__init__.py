"""
Data loading and preprocessing modules for phishing detection.
"""

from .load_data import load_raw_data, load_processed_splits, load_split
from .preprocess import apply_label_mapping, create_minmax_scaler, scale_features
from .split_data import create_train_test_unseen_splits

__all__ = [
    "load_raw_data",
    "load_processed_splits",
    "load_split",
    "apply_label_mapping",
    "create_minmax_scaler",
    "scale_features",
    "create_train_test_unseen_splits",
]


