"""
Advanced Tree-Based Models

Our extensions to the classical models:
- Tuned Random Forest (more trees, depth tuning)
- XGBoost Classifier
- LightGBM Classifier

These models represent state-of-the-art gradient boosting approaches
that typically outperform traditional methods on tabular data.
"""

from typing import Dict, Any, Callable, Optional
import warnings

from sklearn.ensemble import RandomForestClassifier

from src.config import (
    TUNED_RANDOM_FOREST_CONFIG,
    XGBOOST_CONFIG,
    LIGHTGBM_CONFIG,
    RANDOM_SEED,
)

# Optional imports for gradient boosting libraries
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    warnings.warn(
        "XGBoost not installed. Install with: pip install xgboost",
        ImportWarning
    )

try:
    from lightgbm import LGBMClassifier
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    warnings.warn(
        "LightGBM not installed. Install with: pip install lightgbm",
        ImportWarning
    )


def get_tuned_random_forest(**kwargs) -> RandomForestClassifier:
    """
    Create a tuned Random Forest classifier.
    
    This is our enhanced version with:
    - 300 trees (vs 100 in baseline)
    - Tuned max_depth, min_samples_split, min_samples_leaf
    
    Args:
        **kwargs: Override default configuration parameters
        
    Returns:
        Configured RandomForestClassifier instance
        
    Example:
        >>> clf = get_tuned_random_forest(n_estimators=500)
        >>> clf.fit(X_train, y_train)
    """
    config = TUNED_RANDOM_FOREST_CONFIG.copy()
    config.update(kwargs)
    return RandomForestClassifier(**config)


def get_xgboost_classifier(**kwargs) -> Optional["XGBClassifier"]:
    """
    Create an XGBoost classifier.
    
    XGBoost is a gradient boosting framework known for high performance
    on structured/tabular data. Our configuration uses:
    - 400 boosting rounds
    - learning_rate=0.05 for stable convergence
    - Regularization via subsample and colsample_bytree
    
    Args:
        **kwargs: Override default configuration parameters
        
    Returns:
        Configured XGBClassifier instance, or None if XGBoost not available
        
    Raises:
        ImportError: If XGBoost is not installed
        
    Example:
        >>> clf = get_xgboost_classifier(max_depth=7)
        >>> clf.fit(X_train, y_train)
    """
    if not XGBOOST_AVAILABLE:
        raise ImportError(
            "XGBoost is not installed. Install with: pip install xgboost"
        )
    
    config = XGBOOST_CONFIG.copy()
    config.update(kwargs)
    return XGBClassifier(**config)


def get_lightgbm_classifier(**kwargs) -> Optional["LGBMClassifier"]:
    """
    Create a LightGBM classifier.
    
    LightGBM is a gradient boosting framework optimized for speed and
    memory efficiency. Our configuration uses:
    - 400 boosting rounds
    - learning_rate=0.05
    - Regularization via subsample and colsample_bytree
    
    Args:
        **kwargs: Override default configuration parameters
        
    Returns:
        Configured LGBMClassifier instance, or None if LightGBM not available
        
    Raises:
        ImportError: If LightGBM is not installed
        
    Example:
        >>> clf = get_lightgbm_classifier(num_leaves=31)
        >>> clf.fit(X_train, y_train)
    """
    if not LIGHTGBM_AVAILABLE:
        raise ImportError(
            "LightGBM is not installed. Install with: pip install lightgbm"
        )
    
    config = LIGHTGBM_CONFIG.copy()
    config.update(kwargs)
    return LGBMClassifier(**config)


def get_all_advanced_tree_models() -> Dict[str, Callable]:
    """
    Get a dictionary of all advanced tree model factory functions.
    
    Only includes models that are available (installed).
    
    Returns:
        Dictionary mapping model names to factory functions.
        Each factory returns a fresh, unfitted model instance.
        
    Example:
        >>> models = get_all_advanced_tree_models()
        >>> for name, factory in models.items():
        ...     model = factory()
        ...     model.fit(X_train, y_train)
    """
    models = {
        "TunedRandomForest": get_tuned_random_forest,
    }
    
    if XGBOOST_AVAILABLE:
        models["XGBoost"] = get_xgboost_classifier
    
    if LIGHTGBM_AVAILABLE:
        models["LightGBM"] = get_lightgbm_classifier
    
    return models


def get_model_info() -> Dict[str, Dict[str, Any]]:
    """
    Get information about advanced tree models including their configurations.
    
    Returns:
        Dictionary with model names and their configurations/descriptions
    """
    info = {
        "TunedRandomForest": {
            "description": "Random Forest with tuned hyperparameters (300 trees)",
            "config": TUNED_RANDOM_FOREST_CONFIG,
            "available": True,
            "paper_reference": "Our extension - enhanced RF",
        },
        "XGBoost": {
            "description": "XGBoost gradient boosting classifier",
            "config": XGBOOST_CONFIG,
            "available": XGBOOST_AVAILABLE,
            "paper_reference": "Our extension - state-of-the-art boosting",
        },
        "LightGBM": {
            "description": "LightGBM gradient boosting classifier",
            "config": LIGHTGBM_CONFIG,
            "available": LIGHTGBM_AVAILABLE,
            "paper_reference": "Our extension - efficient boosting",
        },
    }
    return info


def check_availability() -> Dict[str, bool]:
    """
    Check which advanced models are available.
    
    Returns:
        Dictionary mapping model names to availability status
    """
    return {
        "TunedRandomForest": True,  # Always available (sklearn)
        "XGBoost": XGBOOST_AVAILABLE,
        "LightGBM": LIGHTGBM_AVAILABLE,
    }


if __name__ == "__main__":
    # Test model creation
    import numpy as np
    
    print("Testing advanced tree model creation...")
    print(f"\nAvailability: {check_availability()}")
    
    # Create dummy data
    X = np.random.rand(100, 30)
    y = np.random.randint(0, 2, 100)
    
    models = get_all_advanced_tree_models()
    
    for name, factory in models.items():
        try:
            model = factory()
            print(f"\n{name}:")
            print(f"  Type: {type(model).__name__}")
            
            # Quick fit test
            model.fit(X[:80], y[:80])
            y_pred = model.predict(X[80:])
            acc = (y_pred == y[80:]).mean()
            print(f"  Quick test accuracy: {acc:.2f}")
        except ImportError as e:
            print(f"\n{name}: Not available - {e}")
    
    print("\nModel information:")
    for name, info in get_model_info().items():
        status = "✓" if info['available'] else "✗"
        print(f"\n[{status}] {name}: {info['description']}")


