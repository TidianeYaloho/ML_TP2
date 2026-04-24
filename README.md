# ML TP2 — Predictive Modeling for Industry 4.0
## MetroPT-3 Air Compressor — Predictive Maintenance

---

## 1. Task Definition

**Task**: Binary classification — anomaly/failure detection  
**Dataset**: MetroPT-3 (UCI ML Repository) — 1,048,575 sensor readings from an industrial air compressor  
**Target variable**: `label` — `0` (Normal) vs `1` (Failure warning, 24h before known failure)  
**Class distribution**: ~95% Normal / ~5% Anomaly (imbalanced)

**Evaluation metrics**: F2-score (recall-prioritized) and PR-AUC, chosen because:
- A missed failure (False Negative) is critical in an industrial context
- PR-AUC is more informative than ROC-AUC under class imbalance

---

## 2. Dataset Download

> The dataset is NOT included due to its size (~151 MB).

Download from the UCI ML Repository:  
🔗 https://archive.ics.uci.edu/dataset/791/metropt+3+dataset

Place the file at the root of this project:
```
TP2/
└── MetroPT3(AirCompressor)(in).csv   ← place here
```

---

## 3. Installation

### Create a virtual environment (recommended)
```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/macOS
```

### Install dependencies
```bash
pip install -r requirements.txt
```

---

## 4. Execution

### Pipeline complet (entraînement + évaluation)
```bash
python main.py
```

The full pipeline runs automatically in 11 steps:

| Step | Description |
|------|-------------|
| 1 | Data loading and date parsing |
| 2 | Data exploration (distributions, missing values) |
| 2b | Temporal feature engineering (rolling windows: 1min, 5min, 30min, 1h) |
| 3b | Label creation (failure periods from MetroPT-3 documentation) |
| 2c | EDA visualization — sensor patterns 48h before failures |
| 3 | Outlier treatment (Winsorization 1%-99%) |
| 4 | Chronological train/val/test split (70/15/15) with temporal leakage check |
| 5 | Feature scaling (StandardScaler fit on train only) |
| 6 | Model training (Logistic Regression, Random Forest, Gradient Boosting, MLP) |
| 7 | Evaluation with threshold tuning (optimal threshold for F2-score) |
| 8-11 | Comparison, selection, compression, final test evaluation |

**Outputs:**
- Figures saved in `figures/`
- Results and metrics printed to console

---

## 5. Project Structure

```
TP2/
├── main.py                  # Entry point — runs the full pipeline
├── requirements.txt         # Python dependencies
├── README.md
├── rapport/
│   └── Rapport_TP2.pdf      # Written report (1-2 pages)
├── figures/                 # Generated visualizations
│   ├── eda_TP2_2020-04-18.png
│   └── eda_TP2_2020-05-29.png
└── src/                     # Pipeline modules
    ├── config.py            # Global config (seed=42, hyperparameters)
    ├── data_loading.py
    ├── data_exploration.py
    ├── temporal_features.py
    ├── label_creation.py
    ├── eda_visualization.py
    ├── data_preprocessing.py
    ├── data_split.py
    ├── feature_scaling.py
    ├── model_training.py
    ├── model_evaluation.py
    ├── model_comparison.py
    ├── model_selection.py
    ├── model_compression.py
    └── final_evaluation.py
```

---

## 4. Execution

### Pipeline complet (entraînement + évaluation)
```bash
python main.py
```

The full pipeline runs automatically in 11 steps:

| Step | Description |
|------|-------------|
| 1 | Data loading and date parsing |
| 2 | Data exploration (distributions, missing values) |
| 2b | Temporal feature engineering (rolling windows: 1min, 5min, 30min, 1h) |
| 3b | Label creation (failure periods from MetroPT-3 documentation) |
| 2c | EDA visualization — sensor patterns 48h before failures |
| 3 | Outlier treatment (Winsorization 1%-99%) |
| 4 | Chronological train/val/test split (70/15/15) with temporal leakage check |
| 5 | Feature scaling (StandardScaler fit on train only) |
| 6 | Model training (Logistic Regression, Random Forest, Gradient Boosting, MLP) |
| 7 | Evaluation with threshold tuning (optimal threshold for F2-score) |
| 8-11 | Comparison, selection, compression, final test evaluation |

**Outputs:**
- Figures saved in `figures/`
- Results and metrics printed to console

<<<<<<< HEAD
---

## 5. Project Structure

```
TP2/
├── main.py                  # Entry point — runs the full pipeline
├── requirements.txt         # Python dependencies
├── README.md
├── rapport/
│   └── Rapport_TP2.pdf      # Written report (1-2 pages)
├── figures/                 # Generated visualizations
│   ├── eda_TP2_2020-04-18.png
│   └── eda_TP2_2020-05-29.png
└── src/                     # Pipeline modules
    ├── config.py            # Global config (seed=42, hyperparameters)
    ├── data_loading.py
    ├── data_exploration.py
    ├── temporal_features.py
    ├── label_creation.py
    ├── eda_visualization.py
    ├── data_preprocessing.py
    ├── data_split.py
    ├── feature_scaling.py
    ├── model_training.py
    ├── model_evaluation.py
    ├── model_comparison.py
    ├── model_selection.py
    ├── model_compression.py
    └── final_evaluation.py
```
=======
Le projet implémente des vérifications strictes pour éviter la fuite temporelle :
- **Assertions automatiques** garantissent que les données de validation et test viennent chronologiquement après l'entraînement
- **Protection critique** pour la maintenance prédictive où l'ordre temporel est essentiel
- **Messages d'erreur clairs** en cas de problème détecté
>>>>>>> a1dab20f6aaa9cc338832a66ce62c9491e17110e

---

## 6. Reproducibility

All experiments use a fixed random seed: **`SEED = 42`** (defined in `src/config.py`).

---

## 7. Key Results Summary

| Model | Precision | Recall | F2 | PR-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.32 | 0.30 | 0.31 | 0.27 |
| **Random Forest** ✓ | **0.25** | **0.66** | **0.50** | **0.26** |
| Gradient Boosting | 0.16 | 0.08 | 0.09 | 0.14 |
| MLP | 0.04 | 0.04 | 0.04 | 0.13 |

**Selected model**: Random Forest (best F2-score on validation set)  
**Optimal threshold**: 0.01 (tuned on validation set to maximize F2)

| Version | F2 (Test) | Model Size | Latency |
|---|---|---|---|
| Original RF | 0.369 | 763 KB | 0.06 ms |
| Pruned RF (ccp_alpha) | — | 144 KB (−81%) | — |

---

## 8. Dependencies

See `requirements.txt`. Main libraries:
- `scikit-learn` — ML models and preprocessing
- `torch` — MLP and model compression (pruning, quantization)
- `pandas`, `numpy` — data manipulation
- `matplotlib`, `seaborn` — visualization
- `imbalanced-learn` — SMOTE (available but not used due to temporal leakage risk)
