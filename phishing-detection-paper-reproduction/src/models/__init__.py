"""
Model definitions for phishing detection.

This module provides:
- Classical models (SVM, Decision Tree, Random Forest, sklearn MLP)
- Advanced tree-based models (XGBoost, LightGBM, tuned RF)
- Neural network models (PyTorch MLP)
"""

from .classical_models import (
    get_svm_classifier,
    get_decision_tree_classifier,
    get_random_forest_classifier,
    get_mlp_classifier,
    get_all_classical_models,
)

from .advanced_tree_models import (
    get_tuned_random_forest,
    get_xgboost_classifier,
    get_lightgbm_classifier,
    get_all_advanced_tree_models,
)

from .nn_models import TorchMLPClassifier

__all__ = [
    # Classical models
    "get_svm_classifier",
    "get_decision_tree_classifier", 
    "get_random_forest_classifier",
    "get_mlp_classifier",
    "get_all_classical_models",
    # Advanced tree models
    "get_tuned_random_forest",
    "get_xgboost_classifier",
    "get_lightgbm_classifier",
    "get_all_advanced_tree_models",
    # Neural network models
    "TorchMLPClassifier",
]


