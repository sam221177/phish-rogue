"""
Cross-Validation Utilities

Implements 5-fold Stratified Cross-Validation with proper data handling:
- MinMaxScaler fit on each training fold only
- Consistent metric computation across folds
- Support for both sklearn and custom models
"""

from typing import Dict, Any, Callable, List, Tuple

import numpy as np
from sklearn.model_selection import StratifiedKFold

from src.config import CV_N_SPLITS, CV_SHUFFLE, RANDOM_SEED
from src.data.preprocess import scale_features_cv
from src.evaluation.metrics import compute_all_metrics
from src.utils.logging_utils import get_logger, log_cv_results

logger = get_logger(__name__)


def cross_validate_model(
    model_factory: Callable,
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = CV_N_SPLITS,
    shuffle: bool = CV_SHUFFLE,
    random_state: int = RANDOM_SEED,
    scale_features: bool = True,
    verbose: bool = True
) -> Dict[str, Dict[str, float]]:
    """
    Perform stratified k-fold cross-validation for a model.
    
    Key features:
    - Stratified splitting maintains class distribution
    - MinMaxScaler fit on each training fold only (prevents data leakage)
    - Computes comprehensive metrics for each fold
    
    Args:
        model_factory: Callable that returns a new, unfitted model instance
        X: Feature array
        y: Label array
        n_splits: Number of CV folds (default: 5)
        shuffle: Whether to shuffle before splitting
        random_state: Random seed for reproducibility
        scale_features: Whether to apply MinMax scaling
        verbose: Whether to log progress
        
    Returns:
        Dictionary with 'mean' and 'std' for each metric, plus 'fold_results'
        
    Example:
        >>> from src.models import get_random_forest_classifier
        >>> results = cross_validate_model(get_random_forest_classifier, X, y)
        >>> print(f"Mean F1: {results['f1']['mean']:.4f} ± {results['f1']['std']:.4f}")
    """
    skf = StratifiedKFold(
        n_splits=n_splits,
        shuffle=shuffle,
        random_state=random_state
    )
    
    # Collect metrics for each fold
    fold_metrics: List[Dict[str, float]] = []
    
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        # Split data
        X_train_fold, X_val_fold = X[train_idx], X[val_idx]
        y_train_fold, y_val_fold = y[train_idx], y[val_idx]
        
        # Scale features (fit on train fold only)
        if scale_features:
            X_train_fold, X_val_fold, _ = scale_features_cv(X_train_fold, X_val_fold)
        
        # Create and train model
        model = model_factory()
        model.fit(X_train_fold, y_train_fold)
        
        # Get predictions
        y_pred = model.predict(X_val_fold)
        
        # Get probabilities if available
        y_prob = None
        if hasattr(model, "predict_proba"):
            try:
                probs = model.predict_proba(X_val_fold)
                y_prob = probs[:, 1] if probs.ndim > 1 else probs
            except Exception:
                pass
        
        # Compute metrics
        metrics = compute_all_metrics(y_val_fold, y_pred, y_prob)
        fold_metrics.append(metrics)
        
        if verbose:
            logger.debug(f"  Fold {fold_idx + 1}: Acc={metrics['accuracy']:.4f}, "
                        f"F1={metrics['f1']:.4f}")
    
    # Aggregate results
    metric_names = ["accuracy", "precision", "recall", "f1", "tpr", "tnr"]
    if "roc_auc" in fold_metrics[0]:
        metric_names.append("roc_auc")
    
    results = {}
    for metric in metric_names:
        values = [fm[metric] for fm in fold_metrics]
        results[metric] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "values": values
        }
    
    results["fold_results"] = fold_metrics
    
    return results


def cross_validate_all_models(
    model_factories: Dict[str, Callable],
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = CV_N_SPLITS,
    shuffle: bool = CV_SHUFFLE,
    random_state: int = RANDOM_SEED,
    scale_features: bool = True,
    verbose: bool = True
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """
    Perform cross-validation for multiple models.
    
    Args:
        model_factories: Dict mapping model names to factory functions
        X: Feature array
        y: Label array
        n_splits: Number of CV folds
        shuffle: Whether to shuffle before splitting
        random_state: Random seed
        scale_features: Whether to apply MinMax scaling
        verbose: Whether to log progress
        
    Returns:
        Dictionary mapping model names to their CV results
        
    Example:
        >>> from src.models import get_all_classical_models
        >>> results = cross_validate_all_models(get_all_classical_models(), X, y)
        >>> for name, res in results.items():
        ...     print(f"{name}: F1={res['f1']['mean']:.4f}")
    """
    all_results = {}
    
    for name, factory in model_factories.items():
        if verbose:
            logger.info(f"Cross-validating {name}...")
        
        try:
            results = cross_validate_model(
                model_factory=factory,
                X=X, y=y,
                n_splits=n_splits,
                shuffle=shuffle,
                random_state=random_state,
                scale_features=scale_features,
                verbose=verbose
            )
            all_results[name] = results
            
            if verbose:
                log_cv_results(logger, name, results)
                
        except Exception as e:
            logger.error(f"Error cross-validating {name}: {e}")
            all_results[name] = {"error": str(e)}
    
    return all_results


def format_cv_results(cv_results: Dict[str, Dict[str, float]]) -> str:
    """
    Format cross-validation results as a readable string.
    
    Args:
        cv_results: Results from cross_validate_model
        
    Returns:
        Formatted string
    """
    lines = []
    for metric, values in cv_results.items():
        if metric == "fold_results":
            continue
        if isinstance(values, dict) and "mean" in values:
            lines.append(f"{metric}: {values['mean']:.4f} ± {values['std']:.4f}")
    
    return " | ".join(lines)


def create_cv_summary_table(
    all_results: Dict[str, Dict[str, Dict[str, float]]],
    metrics: List[str] = None
) -> str:
    """
    Create a formatted table summarizing CV results for all models.
    
    Args:
        all_results: Results from cross_validate_all_models
        metrics: List of metrics to include (default: accuracy, f1)
        
    Returns:
        Formatted table string
    """
    if metrics is None:
        metrics = ["accuracy", "f1"]
    
    # Header
    header = f"{'Model':<20}"
    for metric in metrics:
        header += f" | {metric.capitalize():>12}"
    
    lines = [header, "-" * len(header)]
    
    # Rows
    for name, results in all_results.items():
        if "error" in results:
            row = f"{name:<20} | Error: {results['error']}"
        else:
            row = f"{name:<20}"
            for metric in metrics:
                if metric in results:
                    mean = results[metric]["mean"]
                    std = results[metric]["std"]
                    row += f" | {mean:.4f}±{std:.4f}"
                else:
                    row += f" |      N/A     "
        lines.append(row)
    
    return "\n".join(lines)


if __name__ == "__main__":
    # Test cross-validation
    print("Testing cross-validation...")
    
    # Create dummy data
    np.random.seed(42)
    X = np.random.rand(200, 30)
    y = np.random.randint(0, 2, 200)
    
    # Test with a simple model
    from sklearn.tree import DecisionTreeClassifier
    
    def dt_factory():
        return DecisionTreeClassifier(random_state=42)
    
    results = cross_validate_model(dt_factory, X, y, verbose=True)
    
    print("\nCV Results:")
    print(format_cv_results(results))
    
    # Test multiple models
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import SVC
    
    factories = {
        "DecisionTree": dt_factory,
        "RandomForest": lambda: RandomForestClassifier(n_estimators=10, random_state=42),
        "SVM": lambda: SVC(kernel='rbf', probability=True, random_state=42),
    }
    
    all_results = cross_validate_all_models(factories, X, y)
    
    print("\nAll Models Summary:")
    print(create_cv_summary_table(all_results))


