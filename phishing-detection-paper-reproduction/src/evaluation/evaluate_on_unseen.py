"""
Evaluation on Unseen Validation Set

Functions for evaluating trained models on the held-out unseen validation set.
This is a key innovation of our project - the unseen set is never touched
during model development or hyperparameter tuning.
"""

import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Callable

import numpy as np
import pandas as pd

from src.config import (
    VAL_UNSEEN_PATH,
    TEST_DATA_PATH,
    RESULTS_DIR,
    ensure_directories,
)
from src.data.load_data import load_split
from src.data.preprocess import scale_features
from src.evaluation.metrics import compute_all_metrics, format_metrics, get_classification_report
from src.utils.logging_utils import get_logger, log_model_metrics

logger = get_logger(__name__)


def evaluate_model(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    dataset_name: str = "Unseen",
    compute_proba: bool = True
) -> Dict[str, Any]:
    """
    Evaluate a trained model on a dataset.
    
    Args:
        model: Trained model with predict (and optionally predict_proba) method
        X: Features to evaluate on
        y: True labels
        dataset_name: Name of the dataset for logging
        compute_proba: Whether to compute probability-based metrics
        
    Returns:
        Dictionary containing all metrics
    """
    # Get predictions
    y_pred = model.predict(X)
    
    # Get probabilities if available
    y_prob = None
    if compute_proba and hasattr(model, "predict_proba"):
        try:
            probs = model.predict_proba(X)
            y_prob = probs[:, 1] if probs.ndim > 1 else probs
        except Exception:
            pass  # Model doesn't support predict_proba
    
    # Compute metrics
    metrics = compute_all_metrics(y, y_pred, y_prob)
    metrics["dataset"] = dataset_name
    
    return metrics


def evaluate_all_models(
    models: Dict[str, Any],
    X: np.ndarray,
    y: np.ndarray,
    dataset_name: str = "Unseen",
    verbose: bool = True
) -> Dict[str, Dict[str, Any]]:
    """
    Evaluate multiple trained models on a dataset.
    
    Args:
        models: Dictionary mapping model names to trained models
        X: Features to evaluate on
        y: True labels
        dataset_name: Name of the dataset for logging
        verbose: Whether to print results
        
    Returns:
        Dictionary mapping model names to their metrics
    """
    all_results = {}
    
    for name, model in models.items():
        metrics = evaluate_model(model, X, y, dataset_name)
        all_results[name] = metrics
        
        if verbose:
            log_model_metrics(logger, name, metrics, dataset_name)
    
    return all_results


def compare_test_vs_unseen(
    models: Dict[str, Any],
    X_test: np.ndarray,
    y_test: np.ndarray,
    X_unseen: np.ndarray,
    y_unseen: np.ndarray,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Compare model performance on test set vs unseen validation set.
    
    This comparison reveals how well models generalize to truly unseen data.
    
    Args:
        models: Dictionary mapping model names to trained models
        X_test: Test features
        y_test: Test labels
        X_unseen: Unseen validation features
        y_unseen: Unseen validation labels
        verbose: Whether to print comparison table
        
    Returns:
        DataFrame with comparison metrics
    """
    rows = []
    
    for name, model in models.items():
        # Evaluate on test
        test_metrics = evaluate_model(model, X_test, y_test, "Test", compute_proba=False)
        
        # Evaluate on unseen
        unseen_metrics = evaluate_model(model, X_unseen, y_unseen, "Unseen", compute_proba=False)
        
        row = {
            "model": name,
            "test_accuracy": test_metrics["accuracy"],
            "test_f1": test_metrics["f1"],
            "unseen_accuracy": unseen_metrics["accuracy"],
            "unseen_f1": unseen_metrics["f1"],
            "acc_drop": test_metrics["accuracy"] - unseen_metrics["accuracy"],
            "f1_drop": test_metrics["f1"] - unseen_metrics["f1"],
        }
        rows.append(row)
    
    comparison_df = pd.DataFrame(rows)
    
    if verbose:
        logger.info("\n" + "=" * 80)
        logger.info("Test vs Unseen Comparison")
        logger.info("=" * 80)
        logger.info(f"\n{comparison_df.to_string(index=False)}")
    
    return comparison_df


def save_evaluation_results(
    results: Dict[str, Dict[str, Any]],
    filename: str,
    output_dir: Optional[Path] = None
) -> Path:
    """
    Save evaluation results to a JSON file.
    
    Args:
        results: Dictionary of model results
        filename: Output filename (without extension)
        output_dir: Directory to save to. Defaults to RESULTS_DIR.
        
    Returns:
        Path to saved file
    """
    if output_dir is None:
        output_dir = RESULTS_DIR
    
    ensure_directories()
    
    # Convert numpy types to Python types for JSON serialization
    def convert(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [convert(v) for v in obj]
        return obj
    
    results_clean = convert(results)
    
    filepath = output_dir / f"{filename}.json"
    with open(filepath, "w") as f:
        json.dump(results_clean, f, indent=2)
    
    logger.info(f"Saved results to {filepath}")
    return filepath


def load_evaluation_results(filepath: Path) -> Dict[str, Dict[str, Any]]:
    """
    Load evaluation results from a JSON file.
    
    Args:
        filepath: Path to the JSON file
        
    Returns:
        Dictionary of model results
    """
    with open(filepath, "r") as f:
        return json.load(f)


def create_results_summary(
    results: Dict[str, Dict[str, Any]],
    sort_by: str = "f1"
) -> pd.DataFrame:
    """
    Create a summary DataFrame from evaluation results.
    
    Args:
        results: Dictionary mapping model names to metrics
        sort_by: Metric to sort by (descending)
        
    Returns:
        DataFrame with model comparison
    """
    rows = []
    for name, metrics in results.items():
        row = {
            "model": name,
            "accuracy": metrics.get("accuracy", 0),
            "precision": metrics.get("precision", 0),
            "recall": metrics.get("recall", 0),
            "f1": metrics.get("f1", 0),
            "tpr": metrics.get("tpr", 0),
            "tnr": metrics.get("tnr", 0),
        }
        if "roc_auc" in metrics:
            row["roc_auc"] = metrics["roc_auc"]
        rows.append(row)
    
    df = pd.DataFrame(rows)
    
    if sort_by in df.columns:
        df = df.sort_values(sort_by, ascending=False)
    
    return df


if __name__ == "__main__":
    # Test evaluation functions with dummy model
    print("Testing evaluation functions...")
    
    # Create dummy data
    np.random.seed(42)
    X = np.random.rand(100, 30)
    y = np.random.randint(0, 2, 100)
    
    # Create a simple dummy model
    class DummyModel:
        def predict(self, X):
            return np.random.randint(0, 2, len(X))
        
        def predict_proba(self, X):
            return np.random.rand(len(X), 2)
    
    model = DummyModel()
    
    # Evaluate single model
    metrics = evaluate_model(model, X, y, "Test")
    print(f"\nSingle model metrics: {format_metrics(metrics)}")
    
    # Evaluate multiple models
    models = {"DummyA": DummyModel(), "DummyB": DummyModel()}
    results = evaluate_all_models(models, X, y, "Test")
    
    # Create summary
    summary = create_results_summary(results)
    print(f"\nSummary:\n{summary}")
    
    # Compare test vs unseen
    X_test = np.random.rand(50, 30)
    y_test = np.random.randint(0, 2, 50)
    X_unseen = np.random.rand(50, 30)
    y_unseen = np.random.randint(0, 2, 50)
    
    comparison = compare_test_vs_unseen(
        models, X_test, y_test, X_unseen, y_unseen
    )


