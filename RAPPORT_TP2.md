# 📊 Journal de Développement - ML TP2

## Métadonnées
- **Projet**: Predictive Maintenance - MetroPT-3 Dataset
- **Date de création**: 2026-03-11
- **Objectif**: Détecter les pannes de compresseurs d'air dans un système MetroPT-3

---

## ✅ Étapes Complétées

### 1. Data Loading
- Dataset: MetroPT-3(AirCompressor)(in).csv
- 1,048,575 lignes × 16 colonnes
- Période: 2020-02-01 à 2020-06-26

### 2. Data Exploration
- Analyse des types de données
- Vérification des valeurs manquantes
- Statistiques descriptives

### 3. Temporal Features (Feature Engineering)
- **Fenêtres métriques créées**:
  - Court terme: 60 points (1 min)
  - Moyen terme: 300 points (5 min) - AMÉLIORÉ
  - Long terme: 1800 points (30 min) - AMÉLIORÉ
  - Quotidien: 3600 points (1 h) - AMÉLIORÉ (avant 24h)
  
- **Features par fenêtre**:
  - Moyenne mobile (ma)
  - Écart-type (std)
  - Minimum (min)
  - Maximum (max)
  
- **Features de lag**: 1, 10, 60 points
- **Features cycliques**: hour_sin, hour_cos, dayofweek_sin, dayofweek_cos
- **Total**: 117 nouvelles features → 133 features finales

### 4. Label Creation
- 4 périodes de panne identifiées:
  - Panne 2020-04-18: 8,657 points
  - Panne 2020-05-29: 2,360 points
  - Panne 2020-06-05: 17,315 points
  - Panne 2020-07-15: 0 points (non applicable)
  
- Labels d'avertissement 24h avant chaque panne
- Distribution: 95.15% Normal, 4.85% Anomalie

### 5. EDA Visualization
- Génération de figures pour les patterns pré-panne
- Fichiers sauvegardés dans `figures/`

### 6. Data Preprocessing
- Winsorization (1er-99ème percentile) pour traiter les outliers
- Traitement de 133 features numériques

### 7. Data Split (Anti-Temporal Leakage)
- Train: 70% (734,002 lignes)
- Validation: 15% (157,286 lignes)
- Test: 15% (157,287 lignes)
- **Vérification**: Assertions pour éviter les fuites temporelles ✓

### 8. Feature Scaling
- StandardScaler appliqué

### 9. Model Training
4 modèles entraînés avec `class_weight='balanced'`:
- Logistic Regression
- Random Forest
- Gradient Boosting
- MLP Neural Network

### 10. Model Evaluation
- Métriques: Accuracy, Precision, Recall, F1, F2, ROC-AUC, PR-AUC
- Analyse Feature Importance

### 11. Model Comparison
- Comparaison triée par F2-score
- Meilleur modèle identifié

### 12. Model Compression
- Préparation pour déploiement (PyTorch pruning + quantization)

### 13. Final Evaluation
- Métriques sur test set
- Latence d'inférence mesurée

---

## ⚠️ Observations - Points à Améliorer

### Problème 1: Modèles ne détectent aucune panne
| Métrique | Valeur |
|----------|--------|
| Recall | 0.0000 |
| Precision | 0.0000 |
| Vrais positifs | 0 |
| Faux négatifs | 16,837 |

**Cause**: Les modèles prédisent tout comme "Normal"

### Problème 2: Déséquilibre extrême
- Classe 0 (Normal): 98%
- Classe 1 (Panne): 2%

**Impact**: Même avec `class_weight='balanced'`, les modèles peinent à détecter les anomalies

### Problème 3: Seuils de classification
- Le seuil par défaut (0.5) n'est pas adapté
- PR-AUC montre que les modèles ont du potentiel (RF: 0.16)

---

## 🔧 Améliorations Proposées

### Amélioration 1: Threshold Tuning
- Trouver le seuil optimal sur le validation set
- Objectif: Maximiser le F2-score (priorité au recall)

### Amélioration 2: Réduire les fenêtres temporelles
- Tester 1h au lieu de 24h pour une détection plus précoce
- Ajouter des fenêtres plus fines (5 min, 30 min)

### Amélioration 3: Augmenter les features de lag
- Lag 5, 15, 30 minutes en plus de 1, 10, 60

### Amélioration 4: Cost-Sensitive Learning
- Ajuster les poids des classes manuellement
- Tester `scale_pos_weight` plus agressif

### Amélioration 5: Détection de changement (Change Detection)
- Utiliser des algorithmes专门 pour les séries temporelles
- Ex: Isolation Forest, One-Class SVM

### Amélioration 6: Feature Selection
- Sélectionner les features les plus importantes
- Réduire le bruit

---

## 📈 Résultats APRÈS Améliorations (Threshold Tuning)

### Résultats sur Validation Set

| Modèle | Precision | Recall | F2 | PR-AUC |
|--------|-----------|--------|-----|--------|
| **RandomForest** | **0.25** | **0.66** | **0.50** | **0.26** |
| LogisticRegression | 0.32 | 0.30 | 0.31 | 0.27 |
| GradientBoosting | 0.16 | 0.08 | 0.09 | 0.14 |
| MLP | 0.04 | 0.04 | 0.04 | 0.13 |

**Seuil optimal trouvé: 0.01** (au lieu de 0.5 par défaut)

### Résultats sur Test Set (Random Forest)

| Métrique | Valeur |
|----------|--------|
| Accuracy | 0.777 |
| Precision | 0.224 |
| **Recall** | **0.440** |
| F1 | 0.297 |
| **F2** | **0.369** |

**Matrice de confusion:**
- Vrais positifs (détectés): 7,403
- Faux négatifs (manqués): 9,434
- Faux positifs (fausses alarmes): 25,622

### Amélioration vs Avant

| Avant | Après | Gain |
|-------|-------|------|
| Recall: 0% | Recall: 44% | **+44%** |
| F2: 0 | F2: 0.37 | **+0.37** |
| Pannes détectées: 0 | Pannes détectées: 7,403 | ✅ |

---

## 💡 Analyse de l'Agent (Points clés)

### ✅ Points positifs
1. Threshold tuning a transformé le modèle en outil fonctionnel
2. Random Forest est le meilleur modèle (F2=0.50 sur val, 0.37 sur test)
3. Les features TP3, H1, DV_pressure sont très discriminantes
4. Anti-fuite temporelle bien implémentée

### ⚠️ Points à améliorer
1. **Chute de performance val→test** (0.50 → 0.37): Possible concept drift
2. **Compression**: Le modèle compressé perd en performance
3. **Latence**: 19ms (un peu élevée pour temps réel)

### 📋 Recommandations
1. Utiliser ccp_alpha pour un meilleur pruning du Random Forest
2. Documenter le choix du seuil et le compromis précision/rappel
3. Tester des modèles plus simples (Logistic Regression) pour déploiement

---

## 📈 Résultats Actuels (à améliorer)

| Modèle | PR-AUC | ROC-AUC |
|--------|--------|---------|
| Logistic Regression | 0.1191 | 0.5467 |
| Random Forest | **0.1600** | **0.6264** |
| Gradient Boosting | 0.1175 | 0.4838 |
| MLP | 0.1203 | 0.5552 |

**Meilleur modèle actuel**: Random Forest (PR-AUC: 0.16)

---

## 📊 Feature Importance (Top 5 - Random Forest)

1. DV_pressure_ma_daily (0.0954)
2. DV_pressure_std_daily (0.0662)
3. DV_pressure_max_daily (0.0594)
4. Unnamed: 0_ma_daily (0.0546)
5. TP2_max_medium (0.0486)

**Insight**: DV_pressure (pression de la valve de décharge) est le plus prédictif

---

## 🛠️ Métriques de Déploiement

- Latence d'inférence: 0.06 ms (acceptable pour temps réel < 10ms)

---

## 📝 Notes pour le Rapport

1. **Choix de méthode**: Binary Classification justifié par le besoin de décision binaire (maintenance préventive)
2. **Anti-temporal leakage**: Vérifications implémentées
3. **Limites actuelles**: Threshold tuning implémenté pour améliorer la détection
4. **Prochaines étapes**: Tester les nouvelles améliorations

---

## 🔄 Historique des Modifications

| Date | Modification |
|------|--------------|
| 2026-03-11 | Suppression SMOTE (risque de fuite temporelle) |
| 2026-03-11 | Ajout analyse Feature Importance |
| 2026-03-11 | Exécution training complet - résultats observés |
| 2026-03-11 | Création journal d'observations |
| 2026-03-11 | ✅ IMPLÉMENTÉ: Threshold Tuning (seuil optimal pour F2) |
| 2026-03-11 | ✅ IMPLÉMENTÉ: Fenêtres réduites (5min/30min/1h) |
| 2026-03-11 | ✅ IMPLÉMENTÉ: Sample weights pour Gradient Boosting |

---

*Document à mettre à jour au fur et à mesure des itérations*
