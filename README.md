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
├── MetroPT3(AirCompressor)(in).csv  # Données (150 MB)
├── main.py                            # Lance tout le pipeline
├── README.md
├── requirements.txt
├── figures/                           # Visualisations générées
│   ├── eda_TP2_2020-04-18.png
│   └── eda_TP2_2020-05-29.png
├── models/                           # Modèles entraînés
│   ├── rf_original.pkl
│   └── rf_pruned.pkl
└── src/                              # 17 modules Python
    ├── __init__.py
    ├── config.py
    ├── data_loading.py
    ├── data_exploration.py
    ├── data_preprocessing.py
    ├── data_split.py
    ├── feature_scaling.py
    ├── temporal_features.py
    ├── label_creation.py
    ├── eda_visualization.py
    ├── model_training.py
    ├── model_evaluation.py
    ├── model_comparison.py
    ├── model_selection.py
    ├── model_compression.py
    └── final_evaluation.py
```

## Fonctionnalités Principales

| Aspect | Implémentation |
|--------|----------------|
| **Fenêtres temporelles** | 1min, 5min, 30min, 1h (adaptées au contexte industriel) |
| **Labels** | Pannes réelles MetroPT-3 avec périodes connues |
| **Protection fuite temporelle** | Assertions de vérification stricte |
| **Visualisation** | Patterns 48h avant panne pour validation |
| **Gestion outliers** | Winsorization (plafonnement au lieu de suppression) |
| **Équilibre classes** | SMOTE + class_weight='balanced' |
| **Métriques** | PR-AUC + F2-score (adaptées au déséquilibre) |
| **Compression** | PyTorch pruning magnitude + quantization int8 |
| **Métriques déploiement** | Latence d'inférence + taille modèles |

## Pipeline ML (13 Étapes)

Le pipeline suit un workflow complet de machine learning pour la maintenance prédictive :

| Étape | Module | Description |
|-------|--------|-------------|
| 1 | data_loading.py | Chargement et parsing des données temporelles |
| 2 | data_exploration.py | Analyse exploratoire et classification des capteurs |
| 2b | temporal_features.py | Création des features temporelles (rolling, lag, diff) |
| 2c | eda_visualization.py | Visualisation des patterns pré-panne |
| 3 | data_preprocessing.py | Prétraitement avec Winsorization des outliers |
| 3b | label_creation.py | Génération des labels de pannes |
| 4 | data_split.py | Division chronologique avec protection anti-fuite |
| 5 | feature_scaling.py | Normalisation StandardScaler |
| 6 | model_training.py | Entraînement de 4 modèles (LR, RF, GB, MLP) |
| 7 | model_evaluation.py | Évaluation avec métriques adaptées au déséquilibre |
| 8 | model_comparison.py | Comparaison et tri par F2-score |
| 9 | model_selection.py | Sélection du meilleur modèle |
| 10 | model_compression.py | Compression PyTorch (pruning + quantization) |
| 11 | final_evaluation.py | Évaluation finale + métriques de déploiement |

## Exécution

### Pipeline complet (entraînement + évaluation)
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

Le projet implémente des vérifications strictes pour éviter la fuite temporelle :
- **Assertions automatiques** garantissent que les données de validation et test viennent chronologiquement après l'entraînement
- **Protection critique** pour la maintenance prédictive où l'ordre temporel est essentiel
- **Messages d'erreur clairs** en cas de problème détecté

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
