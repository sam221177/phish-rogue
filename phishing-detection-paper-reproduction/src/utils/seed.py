"""
Random Seed Management

Utilities for setting random seeds to ensure reproducibility across all libraries.
"""

import random
from typing import Optional

import numpy as np

from src.config import RANDOM_SEED


def set_global_seed(seed: Optional[int] = None):
    """
    Set random seeds for reproducibility across all libraries.
    
    Sets seeds for:
    - Python's built-in random module
    - NumPy
    - PyTorch (if available)
    
    Args:
        seed: Random seed value. Defaults to config RANDOM_SEED.
    """
    if seed is None:
        seed = RANDOM_SEED
    
    # Python's built-in random
    random.seed(seed)
    
    # NumPy
    np.random.seed(seed)
    
    # PyTorch (if available)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        
        # For reproducibility with CUDA
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass  # PyTorch not installed
    
    # Scikit-learn uses NumPy's random state, so we're covered there


def seed_worker(worker_id: int):
    """
    Seed function for PyTorch DataLoader workers.
    
    Use this with DataLoader's worker_init_fn parameter to ensure
    reproducibility in multi-worker data loading.
    
    Args:
        worker_id: Worker ID (provided by DataLoader)
    
    Example:
        from torch.utils.data import DataLoader
        from src.utils.seed import seed_worker, RANDOM_SEED
        
        loader = DataLoader(
            dataset,
            batch_size=32,
            worker_init_fn=seed_worker,
            generator=torch.Generator().manual_seed(RANDOM_SEED)
        )
    """
    worker_seed = RANDOM_SEED + worker_id
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_random_state(seed: Optional[int] = None) -> np.random.RandomState:
    """
    Get a NumPy RandomState object with the specified seed.
    
    Useful for sklearn estimators that accept random_state parameter.
    
    Args:
        seed: Random seed. Defaults to config RANDOM_SEED.
        
    Returns:
        NumPy RandomState object
    """
    if seed is None:
        seed = RANDOM_SEED
    return np.random.RandomState(seed)


if __name__ == "__main__":
    # Test seed setting
    print(f"Setting global seed to {RANDOM_SEED}")
    set_global_seed()
    
    # Test reproducibility
    print("\nTesting reproducibility:")
    
    set_global_seed(42)
    vals1 = [random.random() for _ in range(5)]
    np_vals1 = np.random.rand(5)
    
    set_global_seed(42)
    vals2 = [random.random() for _ in range(5)]
    np_vals2 = np.random.rand(5)
    
    print(f"Python random (run 1): {vals1}")
    print(f"Python random (run 2): {vals2}")
    print(f"Match: {vals1 == vals2}")
    
    print(f"\nNumPy random (run 1): {np_vals1}")
    print(f"NumPy random (run 2): {np_vals2}")
    print(f"Match: {np.allclose(np_vals1, np_vals2)}")


