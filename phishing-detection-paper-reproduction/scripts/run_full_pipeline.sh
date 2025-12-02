#!/bin/bash
# =============================================================================
# Run Full Experiment Pipeline
# =============================================================================
# This script executes the complete experiment pipeline:
# 1. Generate data splits
# 2. Train baseline models
# 3. Train advanced models
# 4. Generate comparison reports
#
# Usage:
#   bash scripts/run_full_pipeline.sh
#
# Prerequisites:
#   - Place raw dataset at data/raw/phishing_raw.csv
#   - Install dependencies: pip install -r requirements.txt
# =============================================================================

set -e  # Exit on error

echo "============================================================"
echo "  Phishing Detection - Full Experiment Pipeline"
echo "============================================================"
echo ""
echo "This will run:"
echo "  1. Data preprocessing and splitting"
echo "  2. Baseline model training (SVM, DT, RF, ANN)"
echo "  3. Advanced model training (XGBoost, LightGBM, PyTorch MLP)"
echo ""

# Get the project root directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_ROOT"

START_TIME=$(date +%s)

# Run baseline experiments
echo "============================================================"
echo "PHASE 1: Baseline Models"
echo "============================================================"
bash scripts/run_all_baselines.sh

# Run advanced experiments
echo ""
echo "============================================================"
echo "PHASE 2: Advanced Models"
echo "============================================================"
bash scripts/run_all_advanced.sh

# Summary
END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))

echo ""
echo "============================================================"
echo "  PIPELINE COMPLETE"
echo "============================================================"
echo ""
echo "Total execution time: ${DURATION} seconds"
echo ""
echo "All results saved to: results/"
echo ""
echo "Key files:"
echo "  - results/baseline_results.json"
echo "  - results/advanced_results.json"
echo "  - results/baseline_comparison.csv"
echo "  - results/advanced_comparison.csv"
echo ""
echo "Visualizations: results/figures/"
echo ""
echo "============================================================"


