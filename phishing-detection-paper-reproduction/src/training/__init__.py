"""
Training modules for phishing detection models.

Provides:
- Cross-validation with proper scaling
- Training scripts for baseline models
- Training scripts for advanced models
"""

from .cross_validation import (
    cross_validate_model,
    cross_validate_all_models,
)

from .train_baselines import train_baseline_models
from .train_advanced import train_advanced_models

__all__ = [
    "cross_validate_model",
    "cross_validate_all_models",
    "train_baseline_models",
    "train_advanced_models",
]


