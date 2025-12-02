"""
Global Configuration for Phishing Detection Project

This module centralizes all configuration parameters including:
- File paths for data and results
- Random seeds for reproducibility
- Model hyperparameters
- Training settings
"""

from pathlib import Path

# =============================================================================
# Project Paths
# =============================================================================

# Root directory (assumes this file is in src/)
PROJECT_ROOT = Path(__file__).parent.parent.resolve()

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Data file paths
RAW_DATA_PATH = RAW_DATA_DIR / "phishing_raw.csv"
TRAIN_DATA_PATH = PROCESSED_DATA_DIR / "train.csv"
TEST_DATA_PATH = PROCESSED_DATA_DIR / "test.csv"
VAL_UNSEEN_PATH = PROCESSED_DATA_DIR / "val_unseen.csv"

# Results directory
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# =============================================================================
# Random Seeds for Reproducibility
# =============================================================================

RANDOM_SEED = 42

# =============================================================================
# Dataset Split Ratios
# =============================================================================

# Total must sum to 1.0
TRAIN_RATIO = 0.70  # 70% for training
TEST_RATIO = 0.15   # 15% for testing (hyperparameter tuning evaluation)
VAL_UNSEEN_RATIO = 0.15  # 15% held-out unseen validation

# =============================================================================
# Label Mapping
# =============================================================================

# Original UCI labels: -1 (phishing), 0 (suspicious), 1 (legitimate)
# Our binary mapping: 0 = phishing/suspicious, 1 = legitimate
LABEL_MAPPING = {
    -1: 0,  # Phishing → 0
    0: 0,   # Suspicious → 0 (treat as phishing)
    1: 1,   # Legitimate → 1
}

# Possible label column names in raw data
LABEL_CANDIDATES = [
    "Result", "Label", "label", "target", "Target", 
    "Class", "class", "y", "Outcome", "outcome"
]

# =============================================================================
# Cross-Validation Settings
# =============================================================================

CV_N_SPLITS = 5  # 5-fold stratified cross-validation
CV_SHUFFLE = True

# =============================================================================
# Classical Model Configurations (Paper 1 Reproduction)
# =============================================================================

SVM_CONFIG = {
    "kernel": "rbf",
    "C": 1.0,
    "gamma": "scale",
    "probability": True,
    "random_state": RANDOM_SEED,
}

DECISION_TREE_CONFIG = {
    "criterion": "gini",
    "splitter": "best",
    "random_state": RANDOM_SEED,
}

RANDOM_FOREST_CONFIG = {
    "n_estimators": 100,
    "criterion": "gini",
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}

MLP_SKLEARN_CONFIG = {
    "hidden_layer_sizes": (100,),
    "activation": "relu",
    "solver": "adam",
    "max_iter": 500,
    "random_state": RANDOM_SEED,
}

# =============================================================================
# Advanced Model Configurations (Our Extensions)
# =============================================================================

TUNED_RANDOM_FOREST_CONFIG = {
    "n_estimators": 300,
    "criterion": "gini",
    "max_depth": 20,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}

XGBOOST_CONFIG = {
    "n_estimators": 400,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
    "tree_method": "hist",
}

LIGHTGBM_CONFIG = {
    "n_estimators": 400,
    "max_depth": -1,
    "learning_rate": 0.05,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "objective": "binary",
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
    "verbose": -1,
}

# =============================================================================
# PyTorch MLP Configuration
# =============================================================================

PYTORCH_MLP_CONFIG = {
    "hidden_dims": (64, 32),
    "dropout_rate": 0.2,
    "learning_rate": 1e-3,
    "batch_size": 64,
    "max_epochs": 50,
    "early_stopping_patience": 10,
}

# =============================================================================
# Utility Functions
# =============================================================================

def ensure_directories():
    """Create necessary directories if they don't exist."""
    directories = [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        RESULTS_DIR,
        FIGURES_DIR,
    ]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


def get_model_configs():
    """Return a dictionary of all model configurations."""
    return {
        "svm": SVM_CONFIG,
        "decision_tree": DECISION_TREE_CONFIG,
        "random_forest": RANDOM_FOREST_CONFIG,
        "mlp_sklearn": MLP_SKLEARN_CONFIG,
        "tuned_random_forest": TUNED_RANDOM_FOREST_CONFIG,
        "xgboost": XGBOOST_CONFIG,
        "lightgbm": LIGHTGBM_CONFIG,
        "pytorch_mlp": PYTORCH_MLP_CONFIG,
    }


