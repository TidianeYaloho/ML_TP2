# src/config.py
"""Configuration for ML TP2"""

import os

# Random seed for reproducibility
SEED = 42

# Data paths
DATA_PATH = os.path.join(os.path.dirname(__file__), '..', '..', 'MetroPT3(AirCompressor)(in).csv')
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'data')

# Experiment settings
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Model hyperparameters
MODELS = {
    'logistic_regression': {
        'C': 1.0,
        'penalty': 'l2',
        'solver': 'lbfgs',
        'max_iter': 1000
    },
    'random_forest': {
        'n_estimators': 100,
        'max_depth': 10,
        'min_samples_split': 5,
        'min_samples_leaf': 2
    },
    'gradient_boosting': {
        'n_estimators': 100,
        'max_depth': 5,
        'learning_rate': 0.1
    },
    'mlp': {
        'hidden_layer_sizes': (64, 32),
        'activation': 'relu',
        'alpha': 0.001,
        'learning_rate': 'adaptive',
        'max_iter': 500
    }
}

# Evaluation metrics
METRICS = {
    'classification': ['accuracy', 'precision', 'recall', 'f1', 'roc_auc'],
    'regression': ['mae', 'mse', 'rmse', 'r2']
}
