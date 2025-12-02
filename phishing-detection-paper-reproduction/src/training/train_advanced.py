"""
Training Script for Advanced Models

Trains our extended model suite:
- Tuned Random Forest (300 trees)
- XGBoost
- LightGBM
- PyTorch MLP

Pipeline:
1. Load processed train/test/unseen splits
2. Run 5-fold CV on training data
3. Train final models on full training set
4. Evaluate on test and unseen validation sets
5. Save results and compare with baselines
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Any, Callable

import numpy as np

from src.config import (
    TRAIN_DATA_PATH,
    TEST_DATA_PATH,
    VAL_UNSEEN_PATH,
    RESULTS_DIR,
    RANDOM_SEED,
    ensure_directories,
)
from src.data.load_data import load_processed_splits
from src.data.preprocess import scale_features
from src.models.advanced_tree_models import get_all_advanced_tree_models, check_availability
from src.models.nn_models import TorchMLPClassifier, TORCH_AVAILABLE
from src.training.cross_validation import cross_validate_all_models, create_cv_summary_table
from src.evaluation.metrics import compute_all_metrics, format_metrics
from src.evaluation.evaluate_on_unseen import (
    compare_test_vs_unseen,
    save_evaluation_results,
    create_results_summary,
)
from src.evaluation.plots import (
    plot_confusion_matrix,
    plot_model_comparison,
    plot_metric_comparison,
    plot_test_vs_unseen,
)
from src.utils.logging_utils import get_logger, log_experiment_start, log_experiment_end
from src.utils.seed import set_global_seed

logger = get_logger(__name__)


def get_all_advanced_models(input_dim: int) -> Dict[str, Callable]:
    """
    Get all advanced model factories including PyTorch MLP.
    
    Args:
        input_dim: Number of input features (needed for PyTorch MLP)
        
    Returns:
        Dictionary mapping model names to factory functions
    """
    models = get_all_advanced_tree_models()
    
    if TORCH_AVAILABLE:
        models["PyTorchMLP"] = lambda: TorchMLPClassifier(
            input_dim=input_dim,
            random_state=RANDOM_SEED
        )
    else:
        logger.warning("PyTorch not available. Skipping PyTorchMLP model.")
    
    return models


def train_advanced_models(
    train_path: Path = None,
    test_path: Path = None,
    val_path: Path = None,
    output_dir: Path = None,
    run_cv: bool = True,
    save_plots: bool = True,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Train and evaluate all advanced models.
    
    Args:
        train_path: Path to training data CSV
        test_path: Path to test data CSV
        val_path: Path to unseen validation data CSV
        output_dir: Directory to save results
        run_cv: Whether to run cross-validation
        save_plots: Whether to save visualization plots
        verbose: Whether to print detailed output
        
    Returns:
        Dictionary containing all results
    """
    # Set paths
    train_path = train_path or TRAIN_DATA_PATH
    test_path = test_path or TEST_DATA_PATH
    val_path = val_path or VAL_UNSEEN_PATH
    output_dir = output_dir or RESULTS_DIR
    
    # Ensure directories exist
    ensure_directories()
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    # Set random seed
    set_global_seed(RANDOM_SEED)
    
    # Check model availability
    availability = check_availability()
    availability["PyTorchMLP"] = TORCH_AVAILABLE
    logger.info(f"Model availability: {availability}")
    
    # Log experiment start
    log_experiment_start(logger, "Advanced Models Training", {
        "train_path": str(train_path),
        "test_path": str(test_path),
        "val_path": str(val_path),
        "run_cv": run_cv,
        "availability": availability,
    })
    
    # Load data
    logger.info("Loading data...")
    X_train, y_train, X_test, y_test, X_val, y_val = load_processed_splits(
        train_path, test_path, val_path
    )
    
    logger.info(f"Train: {X_train.shape}, Test: {X_test.shape}, Val: {X_val.shape}")
    logger.info(f"Train labels: 0={np.sum(y_train==0)}, 1={np.sum(y_train==1)}")
    
    # Scale features (fit on train only)
    logger.info("Scaling features...")
    X_train_scaled, X_test_scaled, X_val_scaled, scaler = scale_features(
        X_train, X_test, X_val
    )
    
    input_dim = X_train_scaled.shape[1]
    
    # Get model factories
    model_factories = get_all_advanced_models(input_dim)
    
    results = {
        "cv_results": {},
        "test_results": {},
        "unseen_results": {},
        "trained_models": {},
    }
    
    # Cross-validation
    if run_cv:
        logger.info("\n" + "=" * 70)
        logger.info("Running 5-Fold Cross-Validation on Training Data")
        logger.info("=" * 70)
        
        cv_results = cross_validate_all_models(
            model_factories, X_train_scaled, y_train, verbose=verbose
        )
        results["cv_results"] = cv_results
        
        if verbose:
            logger.info("\nCV Summary:")
            logger.info(create_cv_summary_table(cv_results))
    
    # Train final models and evaluate
    logger.info("\n" + "=" * 70)
    logger.info("Training Final Models on Full Training Set")
    logger.info("=" * 70)
    
    trained_models = {}
    test_results = {}
    unseen_results = {}
    
    for name, factory in model_factories.items():
        logger.info(f"\nTraining {name}...")
        
        try:
            # Train on full training data
            model = factory()
            
            # Special handling for PyTorch MLP (needs validation data for early stopping)
            if name == "PyTorchMLP":
                # Use a portion of training data for validation during training
                from sklearn.model_selection import train_test_split
                X_tr, X_val_inner, y_tr, y_val_inner = train_test_split(
                    X_train_scaled, y_train,
                    test_size=0.1, stratify=y_train, random_state=RANDOM_SEED
                )
                model.fit(X_tr, y_tr, X_val_inner, y_val_inner, verbose=verbose)
            else:
                model.fit(X_train_scaled, y_train)
            
            trained_models[name] = model
            
            # Evaluate on test set
            y_pred_test = model.predict(X_test_scaled)
            y_prob_test = None
            if hasattr(model, "predict_proba"):
                try:
                    probs = model.predict_proba(X_test_scaled)
                    y_prob_test = probs[:, 1] if probs.ndim > 1 else probs
                except Exception:
                    pass
            
            test_metrics = compute_all_metrics(y_test, y_pred_test, y_prob_test)
            test_results[name] = test_metrics
            
            logger.info(f"  [TEST] {format_metrics(test_metrics)}")
            
            # Evaluate on unseen validation set
            y_pred_val = model.predict(X_val_scaled)
            y_prob_val = None
            if hasattr(model, "predict_proba"):
                try:
                    probs = model.predict_proba(X_val_scaled)
                    y_prob_val = probs[:, 1] if probs.ndim > 1 else probs
                except Exception:
                    pass
            
            unseen_metrics = compute_all_metrics(y_val, y_pred_val, y_prob_val)
            unseen_results[name] = unseen_metrics
            
            logger.info(f"  [UNSEEN] {format_metrics(unseen_metrics)}")
            
            # Save confusion matrix plot
            if save_plots:
                cm = np.array([
                    [test_metrics["confusion_matrix"]["tn"], test_metrics["confusion_matrix"]["fp"]],
                    [test_metrics["confusion_matrix"]["fn"], test_metrics["confusion_matrix"]["tp"]]
                ])
                plot_confusion_matrix(
                    cm, title=f"{name} - Test Set Confusion Matrix",
                    save_path=figures_dir / f"cm_{name.lower()}_test.png"
                )
                
        except Exception as e:
            logger.error(f"Error training {name}: {e}")
            import traceback
            traceback.print_exc()
    
    results["test_results"] = test_results
    results["unseen_results"] = unseen_results
    results["trained_models"] = trained_models
    
    # Compare test vs unseen
    if trained_models:
        logger.info("\n" + "=" * 70)
        logger.info("Test vs Unseen Validation Comparison")
        logger.info("=" * 70)
        
        comparison_df = compare_test_vs_unseen(
            trained_models, X_test_scaled, y_test, X_val_scaled, y_val, verbose=verbose
        )
        
        # Save results
        logger.info("\nSaving results...")
        
        # Remove trained models from results before saving
        results_to_save = {
            "cv_results": results["cv_results"],
            "test_results": results["test_results"],
            "unseen_results": results["unseen_results"],
        }
        
        save_evaluation_results(results_to_save, "advanced_results", output_dir)
        
        # Save comparison CSV
        comparison_df.to_csv(output_dir / "advanced_comparison.csv", index=False)
        
        # Save summary tables
        test_summary = create_results_summary(test_results)
        test_summary.to_csv(output_dir / "advanced_test_summary.csv", index=False)
        
        unseen_summary = create_results_summary(unseen_results)
        unseen_summary.to_csv(output_dir / "advanced_unseen_summary.csv", index=False)
        
        # Generate plots
        if save_plots and test_results:
            logger.info("Generating plots...")
            
            # F1 comparison
            plot_model_comparison(
                test_results, metric="f1",
                title="Advanced Models - F1 Score (Test Set)",
                save_path=figures_dir / "advanced_f1_comparison.png"
            )
            
            # Metric comparison
            plot_metric_comparison(
                test_results,
                title="Advanced Models - Performance Metrics",
                save_path=figures_dir / "advanced_metrics_comparison.png"
            )
            
            # Test vs Unseen
            plot_test_vs_unseen(
                test_results, unseen_results, metric="f1",
                title="Advanced Models - Test vs Unseen F1",
                save_path=figures_dir / "advanced_test_vs_unseen.png"
            )
        
        # Log experiment end
        if test_results:
            best_model = max(test_results, key=lambda k: test_results[k]["f1"])
            log_experiment_end(logger, "Advanced Models Training", {
                "best_model": best_model,
                "best_test_f1": test_results[best_model]["f1"],
                "best_unseen_f1": unseen_results[best_model]["f1"],
            })
    else:
        logger.warning("No models were successfully trained!")
    
    return results


def main():
    """Main entry point for advanced training script."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate advanced models for phishing detection."
    )
    parser.add_argument(
        "--train", type=Path, default=TRAIN_DATA_PATH,
        help="Path to training data CSV"
    )
    parser.add_argument(
        "--test", type=Path, default=TEST_DATA_PATH,
        help="Path to test data CSV"
    )
    parser.add_argument(
        "--val", type=Path, default=VAL_UNSEEN_PATH,
        help="Path to unseen validation data CSV"
    )
    parser.add_argument(
        "--output", type=Path, default=RESULTS_DIR,
        help="Output directory for results"
    )
    parser.add_argument(
        "--no-cv", action="store_true",
        help="Skip cross-validation"
    )
    parser.add_argument(
        "--no-plots", action="store_true",
        help="Skip generating plots"
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Reduce output verbosity"
    )
    
    args = parser.parse_args()
    
    train_advanced_models(
        train_path=args.train,
        test_path=args.test,
        val_path=args.val,
        output_dir=args.output,
        run_cv=not args.no_cv,
        save_plots=not args.no_plots,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()


