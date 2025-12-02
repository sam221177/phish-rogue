"""
Dataset Splitting Utilities

Functions for creating train/test/unseen validation splits with stratification.
"""

import argparse
from pathlib import Path
from typing import Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    RAW_DATA_PATH,
    PROCESSED_DATA_DIR,
    TRAIN_DATA_PATH,
    TEST_DATA_PATH,
    VAL_UNSEEN_PATH,
    TRAIN_RATIO,
    TEST_RATIO,
    VAL_UNSEEN_RATIO,
    RANDOM_SEED,
    ensure_directories,
)
from src.data.load_data import load_raw_data, detect_label_column
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def create_train_test_unseen_splits(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float = TRAIN_RATIO,
    test_ratio: float = TEST_RATIO,
    val_ratio: float = VAL_UNSEEN_RATIO,
    random_state: int = RANDOM_SEED
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Create three-way stratified split: train, test, and unseen validation.
    
    This is a key innovation of our project - the unseen validation set is
    never touched during model development and hyperparameter tuning.
    
    Args:
        X: Feature array
        y: Label array
        train_ratio: Fraction for training (default: 0.70)
        test_ratio: Fraction for testing (default: 0.15)
        val_ratio: Fraction for unseen validation (default: 0.15)
        random_state: Random seed for reproducibility
        
    Returns:
        Tuple of (X_train, y_train, X_test, y_test, X_val, y_val)
        
    Raises:
        ValueError: If ratios don't sum to 1.0
    """
    # Validate ratios
    total = train_ratio + test_ratio + val_ratio
    if not np.isclose(total, 1.0):
        raise ValueError(f"Split ratios must sum to 1.0, got {total}")
    
    # First split: separate out the unseen validation set
    # Combined train+test ratio
    train_test_ratio = train_ratio + test_ratio
    
    X_train_test, X_val, y_train_test, y_val = train_test_split(
        X, y,
        test_size=val_ratio,
        stratify=y,
        random_state=random_state
    )
    
    # Second split: separate train and test from the remaining data
    # Calculate test ratio relative to train+test
    relative_test_ratio = test_ratio / train_test_ratio
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_train_test, y_train_test,
        test_size=relative_test_ratio,
        stratify=y_train_test,
        random_state=random_state
    )
    
    return X_train, y_train, X_test, y_test, X_val, y_val


def save_splits_to_csv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_names: list,
    label_col: str = "Result",
    output_dir: Optional[Path] = None
) -> Tuple[Path, Path, Path]:
    """
    Save the three splits to CSV files.
    
    Args:
        X_train, y_train: Training data
        X_test, y_test: Test data
        X_val, y_val: Unseen validation data
        feature_names: List of feature column names
        label_col: Name for the label column
        output_dir: Directory to save files. Defaults to config PROCESSED_DATA_DIR.
        
    Returns:
        Tuple of (train_path, test_path, val_path)
    """
    if output_dir is None:
        output_dir = PROCESSED_DATA_DIR
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Helper to create DataFrame and save
    def save_split(X, y, filename):
        df = pd.DataFrame(X, columns=feature_names)
        df[label_col] = y
        filepath = output_dir / filename
        df.to_csv(filepath, index=False)
        return filepath
    
    train_path = save_split(X_train, y_train, "train.csv")
    test_path = save_split(X_test, y_test, "test.csv")
    val_path = save_split(X_val, y_val, "val_unseen.csv")
    
    return train_path, test_path, val_path


def print_split_statistics(
    y_train: np.ndarray,
    y_test: np.ndarray,
    y_val: np.ndarray
):
    """Print statistics about the data splits."""
    def get_stats(y, name):
        total = len(y)
        phishing = (y == 0).sum()
        legit = (y == 1).sum()
        return {
            "name": name,
            "total": total,
            "phishing": phishing,
            "legitimate": legit,
            "phishing_pct": 100 * phishing / total,
            "legit_pct": 100 * legit / total
        }
    
    stats = [
        get_stats(y_train, "Train"),
        get_stats(y_test, "Test"),
        get_stats(y_val, "Val (Unseen)")
    ]
    
    logger.info("=" * 70)
    logger.info("Dataset Split Statistics")
    logger.info("=" * 70)
    logger.info(f"{'Split':<15} {'Total':>8} {'Phishing':>10} {'Legitimate':>12} {'Phish %':>10}")
    logger.info("-" * 70)
    
    for s in stats:
        logger.info(
            f"{s['name']:<15} {s['total']:>8} {s['phishing']:>10} "
            f"{s['legitimate']:>12} {s['phishing_pct']:>9.1f}%"
        )
    
    logger.info("=" * 70)
    total_all = sum(s['total'] for s in stats)
    logger.info(f"Total samples: {total_all}")


def main():
    """Main function to generate train/test/unseen splits from raw data."""
    parser = argparse.ArgumentParser(
        description="Generate train/test/unseen splits from raw phishing data."
    )
    parser.add_argument(
        "--input", "-i",
        type=Path,
        default=RAW_DATA_PATH,
        help=f"Path to raw CSV file (default: {RAW_DATA_PATH})"
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=Path,
        default=PROCESSED_DATA_DIR,
        help=f"Output directory for splits (default: {PROCESSED_DATA_DIR})"
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=TRAIN_RATIO,
        help=f"Training set ratio (default: {TRAIN_RATIO})"
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=TEST_RATIO,
        help=f"Test set ratio (default: {TEST_RATIO})"
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=VAL_UNSEEN_RATIO,
        help=f"Unseen validation ratio (default: {VAL_UNSEEN_RATIO})"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help=f"Random seed (default: {RANDOM_SEED})"
    )
    
    args = parser.parse_args()
    
    # Ensure directories exist
    ensure_directories()
    
    logger.info(f"Loading raw data from: {args.input}")
    
    # Load raw data
    X_df, y, label_col = load_raw_data(args.input, apply_mapping=True)
    feature_names = list(X_df.columns)
    X = X_df.values
    y = y.values
    
    logger.info(f"Loaded {len(X)} samples with {len(feature_names)} features")
    logger.info(f"Label column: {label_col}")
    
    # Create splits
    logger.info(f"Creating splits: {args.train_ratio:.0%} train, "
                f"{args.test_ratio:.0%} test, {args.val_ratio:.0%} unseen val")
    
    X_train, y_train, X_test, y_test, X_val, y_val = create_train_test_unseen_splits(
        X, y,
        train_ratio=args.train_ratio,
        test_ratio=args.test_ratio,
        val_ratio=args.val_ratio,
        random_state=args.seed
    )
    
    # Print statistics
    print_split_statistics(y_train, y_test, y_val)
    
    # Save to CSV
    train_path, test_path, val_path = save_splits_to_csv(
        X_train, y_train,
        X_test, y_test,
        X_val, y_val,
        feature_names=feature_names,
        label_col=label_col,
        output_dir=args.output_dir
    )
    
    logger.info(f"Saved train set to: {train_path}")
    logger.info(f"Saved test set to: {test_path}")
    logger.info(f"Saved unseen validation set to: {val_path}")
    logger.info("Done!")


if __name__ == "__main__":
    main()


