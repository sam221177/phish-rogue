#!/bin/bash
# =============================================================================
# Run All Advanced Experiments
# =============================================================================
# This script executes the advanced model training pipeline:
# 1. Ensure data splits exist
# 2. Train and evaluate advanced models:
#    - Tuned Random Forest (300 trees)
#    - XGBoost
#    - LightGBM
#    - PyTorch MLP
# 3. Save results to results/ directory
#
# Usage:
#   bash scripts/run_all_advanced.sh
#
# Prerequisites:
#   - Place raw dataset at data/raw/phishing_raw.csv
#   - Install dependencies: pip install -r requirements.txt
#   - Optional: GPU for PyTorch acceleration
# =============================================================================

set -e  # Exit on error

echo "=============================================="
echo "Phishing Detection - Advanced Models Training"
echo "=============================================="
echo ""

# Get the project root directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Change to project root
cd "$PROJECT_ROOT"

echo "Project root: $PROJECT_ROOT"
echo ""

# Check Python version
echo "Python version:"
python --version
echo ""

# Check for optional dependencies
echo "Checking dependencies..."

python -c "import xgboost; print('✓ XGBoost available')" 2>/dev/null || echo "⚠️  XGBoost not installed (optional)"
python -c "import lightgbm; print('✓ LightGBM available')" 2>/dev/null || echo "⚠️  LightGBM not installed (optional)"
python -c "import torch; print('✓ PyTorch available'); print(f'  CUDA: {torch.cuda.is_available()}'); print(f'  MPS: {torch.backends.mps.is_available() if hasattr(torch.backends, \"mps\") else False}')" 2>/dev/null || echo "⚠️  PyTorch not installed (optional)"

echo ""

# Check if processed data exists
if [ ! -f "data/processed/train.csv" ]; then
    echo "Data splits not found. Creating..."
    
    if [ -f "data/raw/phishing_raw.csv" ]; then
        python -m src.data.split_data
        echo "✓ Data splits created"
    else
        echo "❌ Raw data not found at data/raw/phishing_raw.csv"
        echo "   Please download the UCI Phishing Websites dataset."
        exit 1
    fi
    echo ""
else
    echo "✓ Data splits found"
    echo ""
fi

# Train advanced models
echo "Training advanced models..."
echo "  - Tuned Random Forest (300 trees)"
echo "  - XGBoost (if available)"
echo "  - LightGBM (if available)"
echo "  - PyTorch MLP (if available)"
echo ""

python -m src.training.train_advanced

echo ""
echo "=============================================="
echo "✓ Advanced training complete!"
echo "=============================================="
echo ""
echo "Results saved to:"
echo "  - results/advanced_results.json"
echo "  - results/advanced_test_summary.csv"
echo "  - results/advanced_unseen_summary.csv"
echo "  - results/advanced_comparison.csv"
echo ""
echo "Plots saved to:"
echo "  - results/figures/advanced_*.png"
echo ""


