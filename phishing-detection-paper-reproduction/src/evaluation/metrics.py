"""
Evaluation Metrics

Implements all metrics used for evaluating phishing detection models:
- Accuracy
- Precision
- Recall (Sensitivity)
- F1-Score
- TPR (True Positive Rate) = Recall for positive class
- TNR (True Negative Rate) = Specificity

Convention:
- Class 0 = Phishing (negative class in some contexts)
- Class 1 = Legitimate (positive class)
"""

from typing import Dict, Tuple, Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)


def compute_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute classification accuracy.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        
    Returns:
        Accuracy score in [0, 1]
    """
    return float(accuracy_score(y_true, y_pred))


def compute_precision(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    pos_label: int = 1
) -> float:
    """
    Compute precision score.
    
    Precision = TP / (TP + FP)
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        pos_label: Which label to consider positive
        
    Returns:
        Precision score in [0, 1]
    """
    return float(precision_score(y_true, y_pred, pos_label=pos_label, zero_division=0))


def compute_recall(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    pos_label: int = 1
) -> float:
    """
    Compute recall (sensitivity) score.
    
    Recall = TP / (TP + FN)
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        pos_label: Which label to consider positive
        
    Returns:
        Recall score in [0, 1]
    """
    return float(recall_score(y_true, y_pred, pos_label=pos_label, zero_division=0))


def compute_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    pos_label: int = 1
) -> float:
    """
    Compute F1 score (harmonic mean of precision and recall).
    
    F1 = 2 * (Precision * Recall) / (Precision + Recall)
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        pos_label: Which label to consider positive
        
    Returns:
        F1 score in [0, 1]
    """
    return float(f1_score(y_true, y_pred, pos_label=pos_label, zero_division=0))


def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> np.ndarray:
    """
    Compute the confusion matrix.
    
    Returns matrix in format:
        [[TN, FP],
         [FN, TP]]
    
    Where:
    - TN = True Negatives (correctly predicted phishing)
    - FP = False Positives (phishing predicted as legitimate)
    - FN = False Negatives (legitimate predicted as phishing)
    - TP = True Positives (correctly predicted legitimate)
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        
    Returns:
        2x2 confusion matrix
    """
    return confusion_matrix(y_true, y_pred, labels=[0, 1])


def compute_tpr_tnr(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Tuple[float, float, np.ndarray]:
    """
    Compute True Positive Rate (TPR) and True Negative Rate (TNR).
    
    TPR = TP / (TP + FN) = Sensitivity = Recall for positive class
    TNR = TN / (TN + FP) = Specificity = Recall for negative class
    
    For phishing detection:
    - TPR: Rate of correctly identifying legitimate websites
    - TNR: Rate of correctly identifying phishing websites
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        
    Returns:
        Tuple of (TPR, TNR, confusion_matrix)
    """
    cm = compute_confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    # TPR = TP / (TP + FN)
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    # TNR = TN / (TN + FP)
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    return float(tpr), float(tnr), cm


def compute_roc_auc(
    y_true: np.ndarray,
    y_prob: np.ndarray
) -> float:
    """
    Compute ROC AUC score.
    
    Args:
        y_true: Ground truth labels
        y_prob: Predicted probabilities for positive class
        
    Returns:
        ROC AUC score in [0, 1]
    """
    try:
        return float(roc_auc_score(y_true, y_prob))
    except ValueError:
        # Handle case where only one class is present
        return 0.5


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray = None
) -> Dict[str, Any]:
    """
    Compute all evaluation metrics for a model.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        y_prob: Predicted probabilities (optional, for ROC AUC)
        
    Returns:
        Dictionary containing all metrics:
        - accuracy
        - precision
        - recall
        - f1
        - tpr (True Positive Rate)
        - tnr (True Negative Rate)
        - roc_auc (if y_prob provided)
        - confusion_matrix (as dict with tn, fp, fn, tp)
    """
    tpr, tnr, cm = compute_tpr_tnr(y_true, y_pred)
    
    metrics = {
        "accuracy": compute_accuracy(y_true, y_pred),
        "precision": compute_precision(y_true, y_pred),
        "recall": compute_recall(y_true, y_pred),
        "f1": compute_f1(y_true, y_pred),
        "tpr": tpr,
        "tnr": tnr,
        "confusion_matrix": {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        },
    }
    
    if y_prob is not None:
        metrics["roc_auc"] = compute_roc_auc(y_true, y_prob)
    
    return metrics


def get_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: list = None
) -> str:
    """
    Get a detailed classification report.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        target_names: Names for the classes
        
    Returns:
        Formatted classification report string
    """
    if target_names is None:
        target_names = ["Phishing", "Legitimate"]
    
    return classification_report(
        y_true, y_pred,
        target_names=target_names,
        digits=4,
        zero_division=0
    )


def format_metrics(metrics: Dict[str, Any], precision: int = 4) -> str:
    """
    Format metrics dictionary as a readable string.
    
    Args:
        metrics: Dictionary of metric names and values
        precision: Number of decimal places
        
    Returns:
        Formatted string representation
    """
    lines = []
    for key, value in metrics.items():
        if key == "confusion_matrix":
            continue  # Skip confusion matrix in simple format
        if isinstance(value, float):
            lines.append(f"{key}: {value:.{precision}f}")
        else:
            lines.append(f"{key}: {value}")
    
    return " | ".join(lines)


if __name__ == "__main__":
    # Test metrics computation
    print("Testing metrics computation...")
    
    # Create dummy predictions
    np.random.seed(42)
    y_true = np.random.randint(0, 2, 100)
    y_pred = np.random.randint(0, 2, 100)
    y_prob = np.random.rand(100)
    
    # Compute all metrics
    metrics = compute_all_metrics(y_true, y_pred, y_prob)
    
    print("\nAll Metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")
    
    print(f"\nFormatted: {format_metrics(metrics)}")
    
    print("\nClassification Report:")
    print(get_classification_report(y_true, y_pred))


