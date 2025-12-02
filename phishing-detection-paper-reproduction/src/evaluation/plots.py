"""
Visualization Utilities

Functions for creating plots to visualize model performance:
- Confusion matrix heatmaps
- ROC curves
- Model comparison bar charts
- Metric comparison across datasets
"""

from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple

import numpy as np
import matplotlib.pyplot as plt
import matplotlib

# Use non-interactive backend if no display
matplotlib.use('Agg')

try:
    import seaborn as sns
    SEABORN_AVAILABLE = True
except ImportError:
    SEABORN_AVAILABLE = False

from sklearn.metrics import roc_curve, auc

from src.config import FIGURES_DIR, ensure_directories


def setup_plot_style():
    """Set up consistent plot style."""
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['figure.figsize'] = (10, 6)
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['axes.labelsize'] = 12


def plot_confusion_matrix(
    cm: np.ndarray,
    title: str = "Confusion Matrix",
    class_names: List[str] = None,
    normalize: bool = False,
    cmap: str = "Blues",
    save_path: Optional[Path] = None,
    show: bool = False
) -> plt.Figure:
    """
    Plot a confusion matrix as a heatmap.
    
    Args:
        cm: 2x2 confusion matrix array [[TN, FP], [FN, TP]]
        title: Plot title
        class_names: Names for classes (default: ["Phishing", "Legitimate"])
        normalize: Whether to normalize values
        cmap: Colormap name
        save_path: Path to save figure (optional)
        show: Whether to display the plot
        
    Returns:
        Matplotlib Figure object
    """
    if class_names is None:
        class_names = ["Phishing", "Legitimate"]
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2%'
    else:
        fmt = 'd'
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    if SEABORN_AVAILABLE:
        sns.heatmap(
            cm, annot=True, fmt=fmt, cmap=cmap,
            xticklabels=class_names, yticklabels=class_names,
            ax=ax, cbar=True
        )
    else:
        im = ax.imshow(cm, interpolation='nearest', cmap=cmap)
        ax.figure.colorbar(im, ax=ax)
        ax.set(
            xticks=np.arange(cm.shape[1]),
            yticks=np.arange(cm.shape[0]),
            xticklabels=class_names,
            yticklabels=class_names
        )
        
        # Add text annotations
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, format(cm[i, j], fmt),
                        ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black")
    
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')
    ax.set_title(title)
    
    plt.tight_layout()
    
    if save_path:
        ensure_directories()
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close(fig)
    
    return fig


def plot_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    title: str = "ROC Curve",
    label: str = None,
    save_path: Optional[Path] = None,
    show: bool = False,
    ax: Optional[plt.Axes] = None
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot ROC curve for a single model.
    
    Args:
        y_true: True labels
        y_prob: Predicted probabilities for positive class
        title: Plot title
        label: Label for the curve (model name)
        save_path: Path to save figure (optional)
        show: Whether to display the plot
        ax: Existing axes to plot on (optional)
        
    Returns:
        Tuple of (Figure, Axes)
    """
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    else:
        fig = ax.figure
    
    curve_label = f'{label} (AUC = {roc_auc:.3f})' if label else f'AUC = {roc_auc:.3f}'
    ax.plot(fpr, tpr, linewidth=2, label=curve_label)
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(title)
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        ensure_directories()
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    
    if show:
        plt.show()
    elif ax is None:
        plt.close(fig)
    
    return fig, ax


def plot_multiple_roc_curves(
    models_data: Dict[str, Tuple[np.ndarray, np.ndarray]],
    title: str = "ROC Curve Comparison",
    save_path: Optional[Path] = None,
    show: bool = False
) -> plt.Figure:
    """
    Plot ROC curves for multiple models.
    
    Args:
        models_data: Dict mapping model names to (y_true, y_prob) tuples
        title: Plot title
        save_path: Path to save figure (optional)
        show: Whether to display the plot
        
    Returns:
        Matplotlib Figure object
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(models_data)))
    
    for (name, (y_true, y_prob)), color in zip(models_data.items(), colors):
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, linewidth=2,
                label=f'{name} (AUC = {roc_auc:.3f})')
    
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(title)
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        ensure_directories()
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close(fig)
    
    return fig


def plot_model_comparison(
    results: Dict[str, Dict[str, float]],
    metric: str = "f1",
    title: str = None,
    save_path: Optional[Path] = None,
    show: bool = False
) -> plt.Figure:
    """
    Plot bar chart comparing models on a specific metric.
    
    Args:
        results: Dict mapping model names to metric dictionaries
        metric: Metric to compare (e.g., "f1", "accuracy")
        title: Plot title (auto-generated if None)
        save_path: Path to save figure (optional)
        show: Whether to display the plot
        
    Returns:
        Matplotlib Figure object
    """
    models = list(results.keys())
    values = [results[m].get(metric, 0) for m in models]
    
    # Sort by value
    sorted_indices = np.argsort(values)[::-1]
    models = [models[i] for i in sorted_indices]
    values = [values[i] for i in sorted_indices]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(models)))
    bars = ax.barh(models, values, color=colors)
    
    # Add value labels
    for bar, value in zip(bars, values):
        ax.text(value + 0.01, bar.get_y() + bar.get_height()/2,
                f'{value:.3f}', va='center', fontsize=10)
    
    ax.set_xlabel(metric.upper())
    ax.set_xlim(0, max(values) * 1.15)
    
    if title is None:
        title = f'Model Comparison - {metric.upper()}'
    ax.set_title(title)
    
    plt.tight_layout()
    
    if save_path:
        ensure_directories()
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close(fig)
    
    return fig


def plot_metric_comparison(
    results: Dict[str, Dict[str, float]],
    metrics: List[str] = None,
    title: str = "Model Performance Comparison",
    save_path: Optional[Path] = None,
    show: bool = False
) -> plt.Figure:
    """
    Plot grouped bar chart comparing multiple metrics across models.
    
    Args:
        results: Dict mapping model names to metric dictionaries
        metrics: List of metrics to compare (default: accuracy, precision, recall, f1)
        title: Plot title
        save_path: Path to save figure (optional)
        show: Whether to display the plot
        
    Returns:
        Matplotlib Figure object
    """
    if metrics is None:
        metrics = ["accuracy", "precision", "recall", "f1"]
    
    models = list(results.keys())
    n_models = len(models)
    n_metrics = len(metrics)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(n_models)
    width = 0.8 / n_metrics
    
    colors = plt.cm.Set2(np.linspace(0, 1, n_metrics))
    
    for i, (metric, color) in enumerate(zip(metrics, colors)):
        values = [results[m].get(metric, 0) for m in models]
        offset = (i - n_metrics/2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=metric.capitalize(), color=color)
    
    ax.set_ylabel('Score')
    ax.set_xlabel('Model')
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha='right')
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        ensure_directories()
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close(fig)
    
    return fig


def plot_test_vs_unseen(
    test_results: Dict[str, Dict[str, float]],
    unseen_results: Dict[str, Dict[str, float]],
    metric: str = "f1",
    title: str = None,
    save_path: Optional[Path] = None,
    show: bool = False
) -> plt.Figure:
    """
    Plot comparison of model performance on test vs unseen validation set.
    
    Args:
        test_results: Results on test set
        unseen_results: Results on unseen validation set
        metric: Metric to compare
        title: Plot title
        save_path: Path to save figure (optional)
        show: Whether to display the plot
        
    Returns:
        Matplotlib Figure object
    """
    models = list(test_results.keys())
    test_values = [test_results[m].get(metric, 0) for m in models]
    unseen_values = [unseen_results[m].get(metric, 0) for m in models]
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(models))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, test_values, width, label='Test Set', color='steelblue')
    bars2 = ax.bar(x + width/2, unseen_values, width, label='Unseen Val', color='coral')
    
    ax.set_ylabel(metric.upper())
    ax.set_xlabel('Model')
    
    if title is None:
        title = f'Test vs Unseen Validation - {metric.upper()}'
    ax.set_title(title)
    
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha='right')
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        ensure_directories()
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close(fig)
    
    return fig


if __name__ == "__main__":
    # Test plotting functions
    print("Testing plotting functions...")
    setup_plot_style()
    
    # Create dummy data
    np.random.seed(42)
    
    # Test confusion matrix
    cm = np.array([[85, 15], [10, 90]])
    plot_confusion_matrix(cm, title="Test Confusion Matrix", show=False)
    print("✓ Confusion matrix plot created")
    
    # Test ROC curve
    y_true = np.random.randint(0, 2, 100)
    y_prob = np.random.rand(100)
    plot_roc_curve(y_true, y_prob, label="TestModel", show=False)
    print("✓ ROC curve plot created")
    
    # Test model comparison
    results = {
        "SVM": {"accuracy": 0.92, "precision": 0.91, "recall": 0.93, "f1": 0.92},
        "RF": {"accuracy": 0.95, "precision": 0.94, "recall": 0.96, "f1": 0.95},
        "XGBoost": {"accuracy": 0.97, "precision": 0.96, "recall": 0.98, "f1": 0.97},
    }
    plot_model_comparison(results, metric="f1", show=False)
    print("✓ Model comparison plot created")
    
    plot_metric_comparison(results, show=False)
    print("✓ Metric comparison plot created")
    
    print("\nAll plotting tests passed!")


