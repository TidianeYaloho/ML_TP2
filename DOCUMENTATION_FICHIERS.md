# 📚 Documentation des Fichiers - ML TP2

## Structure du Projet

```
TP2/
├── main.py                 # Point d'entrée
├── requirements.txt        # Dépendances
├── RAPPORT_TP2.md         # Journal de développement
├── src/
│   ├── config.py
│   ├── data_loading.py
│   ├── data_exploration.py
│   ├── temporal_features.py
│   ├── label_creation.py
│   ├── eda_visualization.py
│   ├── data_preprocessing.py
│   ├── data_split.py
│   ├── feature_scaling.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   ├── model_comparison.py
│   ├── model_selection.py
│   ├── model_compression.py
│   └── final_evaluation.py
├── figures/
└── models/
```

---

## 📝 Description des Fichiers

### 1. main.py
**Description**: Script principal qui orchestre tout le pipeline ML  
**Rôle**: Point d'entrée - appelle tous les modules dans l'ordre  
**Partie TP2**: Intégration globale du pipeline  

---

### 2. src/config.py
**Description**: Configuration globale du projet  
**Rôle**: Chemins, constantes, paramètres  
**Partie TP2**: Paramétrage

```python
# Contient: BASE_DIR, DATA_PATH, SEED, etc.
```

---

### 3. src/data_loading.py
**Description**: Chargement des données depuis le CSV  
**Rôle**: 
- Lit le fichier MetroPT3(AirCompressor)(in).csv
- Parse les dates
- Retourne un DataFrame pandas

**Partie TP2**: **Data Loading** (Étape 1)

---

### 4. src/data_exploration.py
**Description**: Exploration initiale des données  
**Rôle**:
- Types de données
- Valeurs manquantes
- Statistiques descriptives

**Partie TP2**: **Data Exploration** (Étape 2)

---

### 5. src/temporal_features.py ⭐
**Description**: Feature Engineering temporel  
**Rôle**:
- Crée des fenêtres glissantes (1min, 5min, 30min, 1h)
- Calcule: moyenne, std, min, max pour chaque fenêtre
- Crée des features de lag (1, 10, 60 points)
- Crée des features cycliques (hour_sin, hour_cos, dayofweek_sin, dayofweek_cos)

**Partie TP2**: **Feature Engineering** (Étape 2b)

---

### 6. src/label_creation.py ⭐
**Description**: Création des labels de panne  
**Rôle**:
- Identifie 4 périodes de panne connues
- Crée les labels "Normal" vs "Anomalie"
- Crée les avertissements 24h avant les pannes

**Partie TP2**: **Label Creation** (Étape 3b)

---

### 7. src/eda_visualization.py
**Description**: Visualisation des patterns pré-panne  
**Rôle**:
- Génère des graphiques des capteurs avant les pannes
- Sauvegarde dans figures/

**Partie TP2**: **EDA Visualization** (Étape 2c)

---

### 8. src/data_preprocessing.py
**Description**: Prétraitement des données  
**Rôle**:
- Winsorization (plafonnement des outliers 1%-99%)
- Traitement des valeurs aberrantes

**Partie TP2**: **Data Preprocessing** (Étape 3)

---

### 9. src/data_split.py ⭐
**Description**: Séparation train/val/test  
**Rôle**:
- Split chronologique (70/15/15)
- Vérification anti-fuite temporelle (assertions)
- Élimine les lignes avec NaN

**Partie TP2**: **Data Split** (Étape 4)

---

### 10. src/feature_scaling.py
**Description**: Normalisation des features  
**Rôle**:
- StandardScaler sur les features numériques
- Fit sur train, transform sur val et test

**Partie TP2**: **Feature Scaling** (Étape 5)

---

### 11. src/model_training.py ⭐
**Description**: Entraînement des modèles  
**Rôle**:
- Entraîne 4 modèles:
  - Logistic Regression (class_weight='balanced')
  - Random Forest (class_weight='balanced')
  - Gradient Boosting (sample_weight)
  - MLP Neural Network

**Partie TP2**: **Model Training** (Étape 6)

---

### 12. src/model_evaluation.py ⭐⭐
**Description**: Évaluation des modèles  
**Rôle**:
- Métriques: Accuracy, Precision, Recall, F1, F2, ROC-AUC, PR-AUC
- **Threshold Tuning**: Trouve le seuil optimal pour F2
- Feature Importance

**Partie TP2**: **Model Evaluation** (Étape 7 + 7b)

---

### 13. src/model_comparison.py
**Description**: Comparaison des modèles  
**Rôle**:
- Tableau comparatif trié par F2
- Affiche les métriques de tous les modèles

**Partie TP2**: **Model Comparison** (Étape 8)

---

### 14. src/model_selection.py
**Description**: Sélection du meilleur modèle  
**Rôle**:
- Choisit le meilleur modèle selon F2
- Affiche le nom et les métriques

**Partie TP2**: **Model Selection** (Étape 9)

---

### 15. src/model_compression.py ⭐
**Description**: Compression du modèle  
**Rôle**:
- Random Forest avec ccp_alpha (pruning)
- Sauvegarde les modèles compressés
- Mesure la réduction de taille

**Partie TP2**: **Model Compression** (Étape 10)

---

### 16. src/final_evaluation.py ⭐
**Description**: Évaluation finale  
**Rôle**:
- Applique le seuil optimal sur le test set
- Matrice de confusion
- Latence d'inférence
- Taille du modèle

**Partie TP2**: **Final Evaluation** (Étape 11)

---

## 🔗 Correspondance avec les Étapes du TP2

| Étape | Fichier(s) | Description |
|-------|------------|--------------|
| 1 | data_loading.py | Chargement données |
| 2 | data_exploration.py | Exploration |
| 2b | temporal_features.py | Features temporelles |
| 2c | eda_visualization.py | Visualisation |
| 3 | data_preprocessing.py | Prétraitement |
| 3b | label_creation.py | Labels |
| 4 | data_split.py | Split |
| 5 | feature_scaling.py | Normalisation |
| 6 | model_training.py | Entraînement |
| 7 | model_evaluation.py | Évaluation |
| 7b | model_evaluation.py | Threshold Tuning |
| 8 | model_comparison.py | Comparaison |
| 9 | model_selection.py | Sélection |
| 10 | model_compression.py | Compression |
| 11 | final_evaluation.py | Évaluation finale |

---

## ⭐ Fichiers Clés (Améliorations)

| Fichier | Amélioration |
|---------|--------------|
| temporal_features.py | Fenêtres réduites (5min/30min/1h) |
| label_creation.py | Labels de pannes réels |
| data_split.py | Anti-fuite temporelle |
| model_evaluation.py | **Threshold Tuning** |
| model_compression.py | **ccp_alpha pruning** |
| final_evaluation.py | Métriques déploiement |

---

## 🎯 Résumé du Pipeline

```
Données brudes
    ↓
[1] data_loading.py → DataFrame
    ↓
[2] data_exploration.py → Stats
    ↓
[2b] temporal_features.py → 133 features
    ↓
[3b] label_creation.py → Labels (Normal/Panne)
    ↓
[2c] eda_visualization.py → Figures
    ↓
[3] data_preprocessing.py → Winsorization
    ↓
[4] data_split.py → Train/Val/Test
    ↓
[5] feature_scaling.py → Normalisé
    ↓
[6] model_training.py → 4 modèles
    ↓
[7] model_evaluation.py → Métriques
    ↓
[7b] Threshold Tuning → Seuil optimal
    ↓
[8] model_comparison.py → Comparaison
    ↓
[9] model_selection.py → Meilleur modèle
    ↓
[10] model_compression.py → Modèle compressé
    ↓
[11] final_evaluation.py → Résultats finaux ✅
```
