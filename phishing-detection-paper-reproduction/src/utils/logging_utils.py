"""
Logging Utilities

Provides nicely formatted logging for experiments and training runs.
"""

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

from src.config import RESULTS_DIR


# Custom formatter with colors for terminal output
class ColoredFormatter(logging.Formatter):
    """Custom formatter with color support for terminal output."""
    
    # ANSI color codes
    COLORS = {
        'DEBUG': '\033[36m',     # Cyan
        'INFO': '\033[32m',      # Green
        'WARNING': '\033[33m',   # Yellow
        'ERROR': '\033[31m',     # Red
        'CRITICAL': '\033[35m',  # Magenta
        'RESET': '\033[0m',      # Reset
    }
    
    def __init__(self, fmt: str, use_colors: bool = True):
        super().__init__(fmt)
        self.use_colors = use_colors
    
    def format(self, record):
        if self.use_colors:
            levelname = record.levelname
            if levelname in self.COLORS:
                record.levelname = (
                    f"{self.COLORS[levelname]}{levelname}{self.COLORS['RESET']}"
                )
        return super().format(record)


def setup_logging(
    level: int = logging.INFO,
    log_file: Optional[Path] = None,
    use_colors: bool = True
) -> logging.Logger:
    """
    Set up logging configuration for the project.
    
    Args:
        level: Logging level (default: INFO)
        log_file: Optional file path to save logs
        use_colors: Whether to use colored output in terminal
        
    Returns:
        Configured root logger
    """
    # Create formatter
    fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    date_fmt = "%Y-%m-%d %H:%M:%S"
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(ColoredFormatter(fmt, use_colors=use_colors))
    
    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    root_logger.handlers = []  # Clear existing handlers
    root_logger.addHandler(console_handler)
    
    # File handler (if specified)
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(logging.Formatter(fmt, date_fmt))
        root_logger.addHandler(file_handler)
    
    return root_logger


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance for a module.
    
    Args:
        name: Logger name (typically __name__)
        
    Returns:
        Logger instance
    """
    logger = logging.getLogger(name)
    
    # If no handlers, set up basic configuration
    if not logging.getLogger().handlers:
        setup_logging()
    
    return logger


def log_experiment_start(
    logger: logging.Logger,
    experiment_name: str,
    config: Optional[dict] = None
):
    """
    Log the start of an experiment with optional configuration.
    
    Args:
        logger: Logger instance
        experiment_name: Name of the experiment
        config: Optional configuration dictionary to log
    """
    logger.info("=" * 70)
    logger.info(f"🚀 Starting Experiment: {experiment_name}")
    logger.info(f"   Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    if config:
        logger.info("   Configuration:")
        for key, value in config.items():
            logger.info(f"      {key}: {value}")
    
    logger.info("=" * 70)


def log_experiment_end(
    logger: logging.Logger,
    experiment_name: str,
    metrics: Optional[dict] = None
):
    """
    Log the end of an experiment with optional metrics.
    
    Args:
        logger: Logger instance
        experiment_name: Name of the experiment
        metrics: Optional metrics dictionary to log
    """
    logger.info("=" * 70)
    logger.info(f"✅ Completed Experiment: {experiment_name}")
    
    if metrics:
        logger.info("   Final Metrics:")
        for key, value in metrics.items():
            if isinstance(value, float):
                logger.info(f"      {key}: {value:.4f}")
            else:
                logger.info(f"      {key}: {value}")
    
    logger.info("=" * 70)


def log_model_metrics(
    logger: logging.Logger,
    model_name: str,
    metrics: dict,
    dataset_name: str = "Test"
):
    """
    Log model evaluation metrics in a formatted way.
    
    Args:
        logger: Logger instance
        model_name: Name of the model
        metrics: Dictionary of metric names and values
        dataset_name: Name of the dataset (e.g., "Test", "Validation")
    """
    logger.info(f"📊 {model_name} - {dataset_name} Results:")
    
    metric_strs = []
    for key, value in metrics.items():
        if isinstance(value, float):
            metric_strs.append(f"{key}={value:.4f}")
        else:
            metric_strs.append(f"{key}={value}")
    
    logger.info(f"   {' | '.join(metric_strs)}")


def log_cv_results(
    logger: logging.Logger,
    model_name: str,
    cv_results: dict
):
    """
    Log cross-validation results.
    
    Args:
        logger: Logger instance
        model_name: Name of the model
        cv_results: Dictionary with 'mean' and 'std' for each metric
    """
    logger.info(f"📈 {model_name} - 5-Fold CV Results:")
    
    for metric, values in cv_results.items():
        if isinstance(values, dict) and 'mean' in values:
            logger.info(
                f"   {metric}: {values['mean']:.4f} ± {values['std']:.4f}"
            )
        elif isinstance(values, float):
            logger.info(f"   {metric}: {values:.4f}")


if __name__ == "__main__":
    # Test logging
    logger = get_logger(__name__)
    
    logger.debug("This is a debug message")
    logger.info("This is an info message")
    logger.warning("This is a warning message")
    logger.error("This is an error message")
    
    log_experiment_start(
        logger,
        "Test Experiment",
        {"model": "RandomForest", "n_estimators": 100}
    )
    
    log_model_metrics(
        logger,
        "RandomForest",
        {"accuracy": 0.9523, "precision": 0.9412, "recall": 0.9567, "f1": 0.9489}
    )
    
    log_experiment_end(
        logger,
        "Test Experiment",
        {"best_f1": 0.9489}
    )


