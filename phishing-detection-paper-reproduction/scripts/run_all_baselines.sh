#!/bin/bash
# =============================================================================
# Run All Baseline Experiments
# =============================================================================
# This script executes the complete baseline model training pipeline:
# 1. Generate train/test/unseen splits (if not already done)
# 2. Train and evaluate baseline models (SVM, DT, RF, ANN)
# 3. Save results to results/ directory
#
# Usage:
#   bash scripts/run_all_baselines.sh
#
# Prerequisites:
#   - Place raw dataset at data/raw/phishing_raw.csv
#   - Install dependencies: pip install -r requirements.txt
# =============================================================================

set -e  # Exit on error

echo "=============================================="
echo "Phishing Detection - Baseline Models Training"
echo "=============================================="
echo ""

# Get the project root directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Change to project root
cd "$PROJECT_ROOT"

echo "Project root: $PROJECT_ROOT"
echo ""

# Check if raw data exists
if [ ! -f "data/raw/phishing_raw.csv" ]; then
    echo "⚠️  Warning: Raw dataset not found at data/raw/phishing_raw.csv"
    echo "   Please download the UCI Phishing Websites dataset and place it there."
    echo ""
    
    # Check if processed data exists as fallback
    if [ -f "data/processed/train.csv" ]; then
        echo "✓ Found processed data splits. Proceeding with training..."
    else
        echo "❌ No data found. Please set up data before running experiments."
        exit 1
    fi
fi

# Step 1: Generate data splits (if needed)
if [ ! -f "data/processed/train.csv" ]; then
    echo "Step 1: Generating train/test/unseen splits..."
    python -m src.data.split_data
    echo "✓ Data splits created"
    echo ""
else
    echo "Step 1: Data splits already exist. Skipping..."
    echo ""
fi

# Step 2: Train baseline models
echo "Step 2: Training baseline models..."
echo "  - SVM with RBF kernel"
echo "  - Decision Tree"
echo "  - Random Forest"
echo "  - ANN (sklearn MLP)"
echo ""

python -m src.training.train_baselines

echo ""
echo "=============================================="
echo "✓ Baseline training complete!"
echo "=============================================="
echo ""
echo "Results saved to:"
echo "  - results/baseline_results.json"
echo "  - results/baseline_test_summary.csv"
echo "  - results/baseline_unseen_summary.csv"
echo "  - results/baseline_comparison.csv"
echo ""
echo "Plots saved to:"
echo "  - results/figures/baseline_*.png"
echo ""


