"""
Evaluation modules for phishing detection models.

Provides:
- Metric computation (accuracy, precision, recall, F1, TPR, TNR)
- Model evaluation on test and unseen validation sets
- Visualization utilities (confusion matrix, ROC curves, bar charts)
"""

from .metrics import (
    compute_all_metrics,
    compute_accuracy,
    compute_precision,
    compute_recall,
    compute_f1,
    compute_tpr_tnr,
    compute_confusion_matrix,
)

from .evaluate_on_unseen import (
    evaluate_model,
    evaluate_all_models,
    compare_test_vs_unseen,
)

from .plots import (
    plot_confusion_matrix,
    plot_roc_curve,
    plot_model_comparison,
    plot_metric_comparison,
)

__all__ = [
    # Metrics
    "compute_all_metrics",
    "compute_accuracy",
    "compute_precision",
    "compute_recall",
    "compute_f1",
    "compute_tpr_tnr",
    "compute_confusion_matrix",
    # Evaluation
    "evaluate_model",
    "evaluate_all_models",
    "compare_test_vs_unseen",
    # Plots
    "plot_confusion_matrix",
    "plot_roc_curve",
    "plot_model_comparison",
    "plot_metric_comparison",
]


