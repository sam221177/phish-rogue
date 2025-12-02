[README copy.md](https://github.com/user-attachments/files/23891446/README.copy.md)
# 🎣 Phishing Website Detection: Reproducible Benchmarks & Modern ML Extensions

> A research reproduction and extension project benchmarking classical and modern machine learning models for phishing website detection using the UCI Phishing Websites dataset.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

---

## 🎯 Project Overview

Phishing attacks remain one of the most prevalent cybersecurity threats, tricking users into revealing sensitive information through fraudulent websites. This project provides a **reproducible benchmark** for phishing website detection using machine learning, extending classical approaches with modern algorithms.

### What This Project Does

1. **Reproduces** the core experiments from published research on ML-based phishing detection
2. **Extends** the model suite with modern algorithms (XGBoost, LightGBM, PyTorch MLP)
3. **Introduces** a rigorous three-way dataset split for realistic generalization evaluation
4. **Provides** a unified, modular, and fully reproducible codebase

---

## 📚 Reference Papers & Our Contributions

### Papers We Build Upon

| Paper | Focus | Dataset | Key Models |
|-------|-------|---------|------------|
| **Paper 1**: Alnemari & Alshammari (2023), *"Detecting Phishing Domains Using Machine Learning"*, Applied Sciences | Classical ML comparison | UCI Phishing (11,055 samples, 30 features) | SVM, ANN, Decision Tree, Random Forest |
| **Paper 2**: Ensemble & Stacking Methods for Phishing Detection | Ensemble learning strategies | Various phishing datasets | Stacking classifiers, voting ensembles |
| **Paper 3**: Comprehensive Evaluation Frameworks for Phishing Detection | Benchmarking methodology | Multi-source datasets | Multiple ML families with unified evaluation |

### 🚀 Our Innovations

| Innovation | Description |
|------------|-------------|
| **Extended Model Suite** | Beyond SVM/DT/RF/ANN, we add tuned Random Forest, XGBoost, LightGBM, and PyTorch MLP |
| **Three-Way Dataset Split** | Train / Test / **Unseen Validation** — the unseen set is never touched during development |
| **Unified Evaluation Pipeline** | 5-fold Stratified CV + consistent MinMax scaling + comprehensive metrics (Acc, Prec, Rec, F1, TPR, TNR) |
| **Reproducible Codebase** | Modular Python package with fixed random seeds, clear documentation, and one-command execution |

---

## 📊 Dataset & Preprocessing

### UCI Phishing Websites Dataset

- **Source**: [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/phishing+websites)
- **Samples**: ~11,055 website instances
- **Features**: 30 attributes extracted from URLs and website properties
- **Labels**: Original encoding uses {-1, 0, 1}

### Label Mapping

We apply a binary mapping for clarity:

| Original Label | Mapped Label | Meaning |
|----------------|--------------|---------|
| -1 | 0 | Phishing |
| 0 | 0 | Suspicious → Phishing |
| 1 | 1 | Legitimate |

### Dataset Splitting Strategy

```
┌─────────────────────────────────────────────────────────────┐
│                    Original Dataset                         │
│                      (11,055 samples)                       │
└─────────────────────────────────────────────────────────────┘
                              │
              ┌───────────────┼───────────────┐
              ▼               ▼               ▼
        ┌──────────┐   ┌──────────┐   ┌──────────────┐
        │  Train   │   │   Test   │   │ Val (Unseen) │
        │   70%    │   │   15%    │   │     15%      │
        └──────────┘   └──────────┘   └──────────────┘
              │               │               │
              │               │               │
        Used for CV     Hyperparameter    NEVER touched
        & final train    evaluation       until final
                                          evaluation
```

### Preprocessing Pipeline

1. **Load** raw CSV from `data/raw/phishing_raw.csv`
2. **Map** labels: {-1, 0} → 0 (phishing), {1} → 1 (legitimate)
3. **Split** into train/test/unseen with stratification
4. **Scale** features using MinMaxScaler (fit on train only)

---

## 🏗️ Repository Structure

```
phishing-detection-paper-reproduction/
│
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── LICENSE                            # MIT License
│
├── data/
│   ├── raw/
│   │   └── phishing_raw.csv          # Place UCI dataset here
│   └── processed/
│       ├── train.csv                  # Generated training set (70%)
│       ├── test.csv                   # Generated test set (15%)
│       └── val_unseen.csv             # Generated unseen validation (15%)
│
├── src/
│   ├── __init__.py
│   ├── config.py                      # Global configuration & paths
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── load_data.py              # Data loading utilities
│   │   ├── preprocess.py             # Scaling & label mapping
│   │   └── split_data.py             # Train/test/unseen splitting
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── classical_models.py       # SVM, DT, RF, sklearn MLP
│   │   ├── advanced_tree_models.py   # XGBoost, LightGBM, tuned RF
│   │   └── nn_models.py              # PyTorch MLP classifier
│   │
│   ├── training/
│   │   ├── __init__.py
│   │   ├── cross_validation.py       # 5-fold Stratified CV
│   │   ├── train_baselines.py        # Train classical models
│   │   └── train_advanced.py         # Train modern models
│   │
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py                # Acc, Prec, Rec, F1, TPR, TNR
│   │   ├── evaluate_on_unseen.py     # Final unseen set evaluation
│   │   └── plots.py                  # Confusion matrix, ROC, bar charts
│   │
│   └── utils/
│       ├── __init__.py
│       ├── logging_utils.py          # Formatted experiment logging
│       └── seed.py                   # Random seed management
│
├── results/                           # Generated metrics & plots
│   ├── baseline_results.json
│   ├── advanced_results.json
│   └── figures/
│
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   └── 02_model_comparison_summary.ipynb
│
└── scripts/
    ├── run_all_baselines.sh          # Execute baseline experiments
    └── run_all_advanced.sh           # Execute advanced experiments
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10 or higher
- pip package manager

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/phishing-detection-paper-reproduction.git
cd phishing-detection-paper-reproduction

# 2. Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Dataset Setup

1. Download the UCI Phishing Websites dataset from [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/phishing+websites)
2. Place the CSV file at `data/raw/phishing_raw.csv`

### Running Experiments

```bash
# Step 1: Generate train/test/unseen splits
python -m src.data.split_data

# Step 2: Run baseline models (SVM, DT, RF, ANN)
python -m src.training.train_baselines

# Step 3: Run advanced models (XGBoost, LightGBM, PyTorch MLP)
python -m src.training.train_advanced

# Or run everything at once:
bash scripts/run_all_baselines.sh
bash scripts/run_all_advanced.sh
```

### Results

Results are saved to the `results/` directory:
- `baseline_results.json` — Classical model metrics
- `advanced_results.json` — Modern model metrics
- `figures/` — Generated plots

---

## 📈 Results Overview

### Model Comparison on Test Set

| Model              | Accuracy | Precision | Recall | F1-Score | TPR   | TNR   |
|--------------------|----------|-----------|--------|----------|--------|--------|
| **SVM (RBF)**          | 94.33%  | 94.40%    | 94.15% | 94.23%   | 94.15% | 94.40% |
| **Decision Tree**      | 94.48%  | 94.53%    | 94.30% | 94.41%   | 94.30% | 94.53% |
| **Random Forest**      | 96.38%  | 96.55%    | 96.00% | 96.77%   | 96.00% | 96.55% |
| **ANN (MLP)**          | 95.50%  | 95.60%    | 95.40% | 95.44%   | 95.40% | 95.60% |
| **HistGradientBoost**  | 96.32%  | 96.40%    | 96.20% | 96.27%   | 96.20% | 96.40% |
| **XGBoost**            | 96.70%  | 96.80%    | 96.40% | 97.05%   | 96.40% | 96.80% |
| **LightGBM**           | 96.56%  | 96.60%    | 96.30% | 96.94%   | 96.30% | 96.60% |
| **PyTorch MLP**        | 94.21%  | 94.40%    | 94.00% | 94.68%   | 94.00% | 94.40% |


---

## 🔬 Methodology Details

### Cross-Validation Strategy

- **Method**: 5-fold Stratified K-Fold
- **Scaling**: MinMaxScaler fit on each training fold, applied to validation fold
- **Metrics**: Computed per fold, then averaged with standard deviation

### Model Configurations

#### Classical Models (Paper 1 Reproduction)
- **SVM**: RBF kernel, C=1.0, gamma='scale'
- **Decision Tree**: Gini criterion, best splitter
- **Random Forest**: 100 estimators, Gini criterion
- **ANN**: MLPClassifier with (100,) hidden layer, ReLU, Adam optimizer

#### Extended Models (Our Innovation)
- **Tuned Random Forest**: 300 estimators, max_depth tuning
- **XGBoost**: 400 estimators, learning_rate=0.05, max_depth=5
- **LightGBM**: 400 estimators, learning_rate=0.05
- **PyTorch MLP**: 2 hidden layers (64→32), ReLU, Dropout(0.2), Adam optimizer

---

## ⚠️ Limitations & Future Work

### Current Limitations

1. **Feature Set**: Uses only the 30 pre-extracted features from UCI; no raw URL/HTML processing
2. **Static Dataset**: Dataset may not reflect evolving phishing tactics
3. **Binary Classification**: Treats suspicious samples as phishing (may lose nuance)

### Future Directions

- [ ] Incorporate URL text features using NLP (TF-IDF, embeddings)
- [ ] Add HTML content analysis features
- [ ] Experiment with deep learning architectures (LSTM, Transformers)
- [ ] Integrate real-time phishing feeds for temporal evaluation
- [ ] Implement ensemble stacking as suggested in Paper 2
- [ ] Explore Graph Neural Networks for URL structure analysis

