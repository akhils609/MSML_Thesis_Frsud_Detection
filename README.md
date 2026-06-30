# A Comparative Study of SMOTE and Generative Model Techniques for Fraud Detection in Imbalanced Transaction Data

## Author: Akhil Suresh
## Masters Thesis - June 2026

---

## Project Overview

This project implements the experimental framework for comparing traditional oversampling (SMOTE) with generative model techniques (GAN, CTGAN) for fraud detection in imbalanced financial transaction data. The study uses the PaySim mobile money transaction dataset.

## Project Structure

```
fraud_detection_thesis/
├── README.md
├── requirements.txt
├── configs/
│   └── experiment_config.yaml
├── data/
│   ├── raw/                    # Original PaySim dataset (download separately)
│   ├── processed/              # Preprocessed train/test splits
│   └── synthetic/              # Generated synthetic fraud samples
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # Dataset loading and initial exploration
│   ├── preprocessing.py        # Data cleaning, feature engineering, train/test split
│   ├── eda.py                  # Exploratory Data Analysis
│   ├── balancing_smote.py      # SMOTE implementation
│   ├── balancing_gan.py        # Vanilla GAN implementation
│   ├── balancing_ctgan.py      # CTGAN implementation
│   ├── models.py               # ML classifier definitions
│   ├── train.py                # Model training pipeline
│   ├── evaluate.py             # Model evaluation and metrics
│   ├── compare.py              # Comparative analysis across techniques
│   └── utils.py                # Utility functions (logging, saving, etc.)
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_balancing_techniques.ipynb
│   ├── 04_model_training.ipynb
│   └── 05_results_analysis.ipynb
├── outputs/
│   ├── figures/                # Plots, charts, visualizations
│   ├── tables/                 # CSV result tables
│   ├── models/                 # Saved trained models
│   └── logs/                   # Training and experiment logs
└── run_experiment.py           # Main entry point to run full pipeline
```

## Setup Instructions

### 1. Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate  # On macOS/Linux
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Download Dataset
Download the PaySim dataset from Kaggle:
- Dataset: https://www.kaggle.com/datasets/ealaxi/paysim1
- Place the CSV file in `data/raw/` directory

### 4. Run the Experiment
```bash
# Run complete pipeline
python run_experiment.py

# Run individual steps
python run_experiment.py --step preprocess
python run_experiment.py --step eda
python run_experiment.py --step balance
python run_experiment.py --step train
python run_experiment.py --step evaluate
python run_experiment.py --step compare
```

## Experiment Design

### Balancing Techniques (Independent Variable)
1. **Baseline** - No balancing (original imbalanced dataset)
2. **SMOTE** - Synthetic Minority Oversampling Technique
3. **GAN** - Vanilla Generative Adversarial Network
4. **CTGAN** - Conditional Tabular GAN

### Classifiers (Dependent Variable Measured Across)
1. Logistic Regression
2. Random Forest
3. Gradient Boosting (XGBoost)
4. Neural Network (MLP)

### Evaluation Metrics
- Precision
- Recall
- F1-Score
- ROC-AUC
- Precision-Recall AUC

## Hardware Requirements
- RAM: 16GB+ recommended (dataset is ~470MB)
- GPU: Optional but recommended for GAN/CTGAN training
- Storage: ~5GB for dataset + outputs

## Timeline
- Phase 1: Literature Review (Mar 3-20)
- Phase 2: Data Collection & Preprocessing (Mar 21-31)
- Phase 3: Data Balancing & EDA (Apr 1-11)
- Phase 4: Model Development (Apr 12 - May 2)
- Phase 5: Evaluation & Analysis (May 3-24)
- Phase 6: Report Writing (May 25 - Jun 10)
