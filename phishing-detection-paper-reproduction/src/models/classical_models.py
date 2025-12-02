"""
Classical Machine Learning Models

Implements the baseline models from Paper 1:
- SVM with RBF kernel
- Decision Tree Classifier
- Random Forest Classifier
- Multi-Layer Perceptron (sklearn)

These are the models used in the original paper for phishing website detection.
"""

from typing import Dict, Any, Callable

from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

from src.config import (
    SVM_CONFIG,
    DECISION_TREE_CONFIG,
    RANDOM_FOREST_CONFIG,
    MLP_SKLEARN_CONFIG,
    RANDOM_SEED,
)


def get_svm_classifier(**kwargs) -> SVC:
    """
    Create an SVM classifier with RBF kernel.
    
    This is one of the baseline models from Paper 1, which showed strong
    performance on the UCI Phishing dataset.
    
    Args:
        **kwargs: Override default configuration parameters
        
    Returns:
        Configured SVC instance
        
    Example:
        >>> clf = get_svm_classifier(C=10.0)
        >>> clf.fit(X_train, y_train)
    """
    config = SVM_CONFIG.copy()
    config.update(kwargs)
    return SVC(**config)


def get_decision_tree_classifier(**kwargs) -> DecisionTreeClassifier:
    """
    Create a Decision Tree classifier.
    
    Uses Gini impurity criterion and best splitter as in the original paper.
    
    Args:
        **kwargs: Override default configuration parameters
        
    Returns:
        Configured DecisionTreeClassifier instance
        
    Example:
        >>> clf = get_decision_tree_classifier(max_depth=10)
        >>> clf.fit(X_train, y_train)
    """
    config = DECISION_TREE_CONFIG.copy()
    config.update(kwargs)
    return DecisionTreeClassifier(**config)


def get_random_forest_classifier(**kwargs) -> RandomForestClassifier:
    """
    Create a Random Forest classifier.
    
    This model achieved the best performance (~97% accuracy) in Paper 1.
    Default configuration uses 100 trees with Gini criterion.
    
    Args:
        **kwargs: Override default configuration parameters
        
    Returns:
        Configured RandomForestClassifier instance
        
    Example:
        >>> clf = get_random_forest_classifier(n_estimators=200)
        >>> clf.fit(X_train, y_train)
    """
    config = RANDOM_FOREST_CONFIG.copy()
    config.update(kwargs)
    return RandomForestClassifier(**config)


def get_mlp_classifier(**kwargs) -> MLPClassifier:
    """
    Create a Multi-Layer Perceptron classifier (sklearn version).
    
    This is the "ANN" baseline from Paper 1. Uses a single hidden layer
    with 100 neurons, ReLU activation, and Adam optimizer.
    
    Args:
        **kwargs: Override default configuration parameters
        
    Returns:
        Configured MLPClassifier instance
        
    Example:
        >>> clf = get_mlp_classifier(hidden_layer_sizes=(100, 50))
        >>> clf.fit(X_train, y_train)
    """
    config = MLP_SKLEARN_CONFIG.copy()
    config.update(kwargs)
    return MLPClassifier(**config)


def get_all_classical_models() -> Dict[str, Callable]:
    """
    Get a dictionary of all classical model factory functions.
    
    Returns:
        Dictionary mapping model names to factory functions.
        Each factory returns a fresh, unfitted model instance.
        
    Example:
        >>> models = get_all_classical_models()
        >>> for name, factory in models.items():
        ...     model = factory()
        ...     model.fit(X_train, y_train)
    """
    return {
        "SVM_RBF": get_svm_classifier,
        "DecisionTree": get_decision_tree_classifier,
        "RandomForest": get_random_forest_classifier,
        "ANN_MLP": get_mlp_classifier,
    }


def get_model_info() -> Dict[str, Dict[str, Any]]:
    """
    Get information about classical models including their configurations.
    
    Returns:
        Dictionary with model names and their configurations/descriptions
    """
    return {
        "SVM_RBF": {
            "description": "Support Vector Machine with RBF kernel",
            "config": SVM_CONFIG,
            "paper_reference": "Paper 1 - Baseline model",
        },
        "DecisionTree": {
            "description": "Decision Tree with Gini criterion",
            "config": DECISION_TREE_CONFIG,
            "paper_reference": "Paper 1 - Baseline model",
        },
        "RandomForest": {
            "description": "Random Forest ensemble (100 trees)",
            "config": RANDOM_FOREST_CONFIG,
            "paper_reference": "Paper 1 - Best performing baseline (~97% acc)",
        },
        "ANN_MLP": {
            "description": "Multi-Layer Perceptron (sklearn)",
            "config": MLP_SKLEARN_CONFIG,
            "paper_reference": "Paper 1 - Neural network baseline",
        },
    }


if __name__ == "__main__":
    # Test model creation
    import numpy as np
    
    print("Testing classical model creation...")
    
    # Create dummy data
    X = np.random.rand(100, 30)
    y = np.random.randint(0, 2, 100)
    
    models = get_all_classical_models()
    
    for name, factory in models.items():
        model = factory()
        print(f"\n{name}:")
        print(f"  Type: {type(model).__name__}")
        
        # Quick fit test
        model.fit(X[:80], y[:80])
        y_pred = model.predict(X[80:])
        acc = (y_pred == y[80:]).mean()
        print(f"  Quick test accuracy: {acc:.2f}")
    
    print("\nModel information:")
    for name, info in get_model_info().items():
        print(f"\n{name}: {info['description']}")


