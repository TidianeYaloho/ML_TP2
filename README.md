# ML TP2 - Predictive Modeling for I4.0

## Virtual Environment: `TP2_ML_ENV`

### Activation (Windows)
```bash
TP2_ML_ENV\Scripts\activate
```

### Installation des dépendances
```bash
pip install numpy pandas scikit-learn imbalanced-learn torch matplotlib seaborn tqdm
```

## Project Structure

```
TP2/
├── TP2_ML_ENV/
├── MetroPT3(AirCompressor)(in).csv
├── main.py                          # Lance tout le pipeline
├── README.md
├── requirements.txt
├── figures/                         # Visualisations générées
└── src/                             # 14 modules
    ├── 01_data_loading.py           # Chargement + parsing dates
    ├── 02_data_exploration.py       # Analyse distributions
    ├── 02b_temporal_features.py     # ⭐ Fenêtres métier (1min, 10min, 1h, 24h)
    ├── 02c_eda_visualization.py     # ⭐ Visualisation patterns pré-panne
    ├── 03_data_preprocessing.py     # Winsorization
    ├── 03b_label_creation.py        # ⭐ Labels pannes MetroPT-3
    ├── 04_data_split.py             # ⭐ Split + anti-fuite temporelle
    ├── 05_feature_scaling.py        # StandardScaler
    ├── 06_model_training.py         # ⭐ SMOTE + class_weight
    ├── 07_model_evaluation.py       # ⭐ F2-score + PR-AUC
    ├── 08_model_comparison.py       # Comparaison
    ├── 09_model_selection.py        # Sélection par F2
    ├── 10_model_compression.py      # ⭐ Pruning + Quantization PyTorch
    └── 11_final_evaluation.py       # ⭐ Test + latence + taille
```

## Améliorations Clés

| Aspect | Avant | Après |
|--------|-------|-------|
| **Fenêtres temporelles** | 10, 60 points fixes | 1min, 10min, 1h, 24h (métier) |
| **Labels** | Hypothétique | Vraies pannes MetroPT-3 |
| **Fuite temporelle** | Non vérifiée | ✅ Assertions de protection |
| **Visualisation** | Aucune | Patterns 48h avant panne |
| **Outliers** | Supprimés | Winsorization (plafonnement) |
| **Déséquilibre** | Ignoré | SMOTE + class_weight |
| **Métriques** | ROC-AUC | PR-AUC + F2-score |
| **Compression** | Simpliste | PyTorch pruning + int8 |
| **Déploiement** | Non mesuré | Latence + taille |

## ML Pipeline (13 Steps)

| Step | Module | Description |
|------|--------|-------------|
| 1 | data_loading.py | Charge CSV avec parsing dates |
| 2 | data_exploration.py | Analyse distributions |
| 2b | temporal_features.py | ⭐ Rolling, lag, diff (fenêtres métier) |
| 2c | eda_visualization.py | ⭐ Graphiques patterns pré-panne |
| 3 | data_preprocessing.py | Winsorization outliers |
| 3b | label_creation.py | ⭐ Labels pannes (0=normal, 1=panne) |
| 4 | data_split.py | ⭐ Split chronologique + anti-fuite |
| 5 | feature_scaling.py | StandardScaler |
| 6 | model_training.py | ⭐ LR, RF, GB, MLP avec SMOTE |
| 7 | model_evaluation.py | ⭐ F2, PR-AUC (vs ROC-AUC) |
| 8 | model_comparison.py | Tableau comparatif |
| 9 | model_selection.py | Sélection par F2 |
| 10 | model_compression.py | ⭐ Pruning magnitude + Quantization int8 |
| 11 | final_evaluation.py | ⭐ Test + métriques déploiement |

## Exécution

```bash
# Activer environnement
TP2_ML_ENV\Scripts\activate

# Installer dépendances
pip install imbalanced-learn torch matplotlib

# Lancer pipeline complet
python main.py
```

## Résultats Attendus

- **F2-score** > 0.8 (privilégie recall - ne pas manquer de pannes)
- **PR-AUC** élevé (métrique adaptée au déséquilibre)
- **Latence** < 100ms (temps réel)
- **Compression** > 50% sans perte significative
- **Figures** dans `figures/` montrant patterns pré-panne

## Protection contre la Fuite Temporelle

```python
# Dans 04_data_split.py
assert train_end_time < val_start_time, "❌ FUITE: train après val!"
assert val_end_time < test_start_time, "❌ FUITE: val après test!"
print("✅ Pas de fuite temporelle")
```

## Métriques pour Maintenance Prédictive

- **F2-score**: Privilégie le recall (beta=2)
  - Faux négatif = panne manquée = CRITIQUE
  - Mieux vaut faux positif (fausse alarme)
  
- **PR-AUC**: Precision-Recall AUC
  - Meilleur que ROC-AUC pour données déséquilibrées
  - Se concentre sur classe positive (pannes)

- **Latence**: Temps d'inférence
  - < 10ms: acceptable pour temps réel
  - < 100ms: acceptable pour monitoring
  - > 100ms: trop lent
