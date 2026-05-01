# Irrigation prediction model

A machine learning ensemble for predicting irrigation needs across diverse
agricultural conditions. This project combines gradient boosting (LightGBM,
XGBoost, CatBoost), neural networks, and stacking to deliver robust
multi-class predictions with ~0.97 macro F1-score (OOF validation).


## Table of contents

- [Overview](#overview)
- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Project structure](#project-structure)
- [Model architecture](#model-architecture)
- [Performance metrics](#performance-metrics)
- [Output](#output)
- [Key insights](#-key-insights)
- [Reproducibility](#-reproducibility)
- [Limitations](#️-limitations)
- [Repository](#repository)


## Overview

Irrigation prediction is a critical agricultural challenge. This model predicts
irrigation needs (Low, Medium, High) based on soil properties, weather patterns,
crop type, and field characteristics. The ensemble approach ensures robustness
across diverse farm conditions and edge cases.

The dataset is synthetically generated, with optional augmentation using the
original dataset.

**Key metrics (OOF validation):**
- Macro F1-score: ~0.97
- Precision (High class): 0.96
- Recall (High class): 0.93
- Training data: 640,000 samples


## Features

- **Multiple ensemble models**: LightGBM, XGBoost, CatBoost, and MLP neural
  network with intelligent model weighting
- **Advanced feature engineering**: 40+ engineered features including
  evapotranspiration proxies, soil-water interactions, and rank-based
  transformations
- **Stacking meta-learner**: Second-level LightGBM model trained on base model
  predictions to capture complex inter-model patterns
- **Class imbalance handling**: Balanced class weights and specialized High-vs-Rest
  binary classifier for minority class boost
- **Calibration & post-processing**: Probability sharpening and adaptive threshold
  tuning for optimal F1 performance
- **Cross-validation framework**: Stratified K-fold with multiple seeds for
  robust out-of-fold estimates


## Requirements

The project requires Python 3.8+ and the following libraries:

- numpy
- pandas
- scikit-learn
- lightgbm
- xgboost
- catboost
- matplotlib
- seaborn
- optuna


## Installation

1. Clone the repository:

```bash
git clone https://github.com/Arya185/irrigation_prediction_model.git
cd irrigation_prediction_model
```

2. Create a virtual environment (recommended):

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```


## Quick start

1. Ensure your CSV data files are in a `data/` directory with the following
   structure:

```
data/
├── train.csv
├── test.csv
├── sample_submission.csv
└── irrigation_prediction.csv (optional, for augmentation)
```

2. Open and run the Jupyter notebook:

```bash
jupyter notebook prediction.ipynb
```

3. The notebook will:
   - Load and validate input data
   - Engineer features and handle class imbalance
   - Train all base models with cross-validation
   - Stack predictions with a meta-learner
   - Apply calibration and threshold optimization
   - Generate `submission.csv` with final predictions

4. Access predictions in the output file:

```bash
cat submission.csv
```


## Project structure

```
arya185-irrigation_prediction_model/
├── prediction.ipynb              # Full pipeline notebook
├── requirements.txt              # Python dependencies
├── data/
│   ├── train.csv                # Training set (630,000 rows)
│   ├── test.csv                 # Test set (270,000 rows)
│   ├── sample_submission.csv     # Submission template
│   └── irrigation_prediction.csv # Augmentation data (optional)
└── submission.csv                # Final predictions (generated)
```


## Model architecture

The pipeline follows a three-stage ensemble strategy:

**Stage 1: Base Models**
- LightGBM (5-fold CV, 2 seeds) → OOF F1: 0.958
- XGBoost (5-fold CV, 2 seeds) → OOF F1: 0.971
- CatBoost (3-fold CV, 2 seeds) → OOF F1: 0.957
- MLP Neural Network (5-fold CV) → Regularized, scaled

**Stage 2: Meta Features**
- Concatenate base model probability outputs (12 features)
- Add per-model statistics (max probability, standard deviation, entropy)
- Include weighted ensemble signal (learnable aggregation)

**Stage 3: Meta-Learner**
- LightGBM classifier trained on 27-dimensional meta feature space
- 5-fold stratified cross-validation on training set predictions
- Final F1-score: 0.971

**Post-processing:**
- Probability calibration via power sharpening (per model)
- Adaptive class-wise rescaling (correction factors: 0.96, 1.00, 1.04)
- Threshold optimization for High class (threshold=0.30, boost=1.05)


## Performance metrics

**Base Model OOF Scores (Macro F1)**

- LightGBM (5-fold, 2 seeds): ~0.96
- XGBoost (5-fold, 2 seeds): ~0.97
- CatBoost (3-fold, 2 seeds): ~0.95
- MLP Neural Network (5-fold): Auxiliary model

**Final Ensemble Performance**

```
Macro F1-score: 0.9707
Accuracy: 0.99

Per-class metrics:
                Precision  Recall  F1-Score  Support
Low             0.99       1.00    0.99      375,781
Medium          0.99       0.97    0.98      242,874
High            0.96       0.93    0.94      21,345

Weighted Avg    0.99       0.99    0.99      640,000
```

**Confusion Matrix (Stacked Predictions)**

```
         Low    Medium  High
Low      374,116  1,665    0
Medium   5,335  236,656  883
High     0      1,591   19,754
```

**Model Weights in Ensemble**

- LightGBM: 0.42
- XGBoost: 0.35
- CatBoost: 0.23
- Neural Network: 0.05


## Output

The model generates `submission.csv` with the following format:

```
id,Irrigation_Need
630000,Low
630001,Low
630002,Low
...
```

Columns:
- **id**: Test sample identifier
- **Irrigation_Need**: Predicted class (Low, Medium, or High)


## 🔍 Key insights

- Rainfall, soil moisture, and temperature interactions were the strongest
  predictors
- Rank-based features improved generalization across distributions
- XGBoost and LightGBM showed superior performance; weighted accordingly in
  ensemble


## 🔁 Reproducibility

- Set random seeds to 42 (primary) and 52 (secondary seed for robustness)
- Use Stratified K-Fold cross-validation with seed alignment
- Ensure data is placed in the `data/` directory with exact column names
- Run notebook cells sequentially to maintain state


## ⚠️ Limitations

- Dataset is partially synthetic, which may differ from real-world distributions
- Ensemble complexity increases training time (2-3 hours on standard hardware)
- Model is not optimized for real-time inference
- CatBoost requires careful tuning; performance varies by hyperparameter choices


## Repository

Project repository: [GitHub - Irrigation Prediction
Model](https://github.com/Arya185/irrigation_prediction_model)

For issues, contributions, or questions, visit the repository.
