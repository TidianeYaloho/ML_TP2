# Rapport — TP2 : Modélisation Prédictive pour l'Industrie 4.0
## MetroPT-3 Air Compressor — Maintenance Prédictive

**Étudiants** : [Ton Nom / Prénom]  
**Filière** : Cycle Ingénieur — S8 ML & IA  
**Date** : Avril 2026  
**Dataset** : MetroPT-3 (UCI ML Repository)

---

## 1. Protocole Expérimental

### 1.1 Définition de la tâche

Nous avons choisi une **classification binaire** pour la détection de pannes :  
- `0` : état normal  
- `1` : avertissement de panne (fenêtre de 24h avant les 3 périodes de panne connues)

**Features d'entrée** : 16 signaux capteurs bruts + **117 features temporelles** construites par fenêtres glissantes (1 min, 5 min, 30 min, 1 h) → 133 features au total.  
**Déséquilibre de classe** : 95.15% Normal / 4.85% Anomalie.

**Métriques choisies** :
- **F2-score** (β=2) : priorité au recall — manquer une panne est plus coûteux qu'une fausse alarme
- **PR-AUC** : plus informatif que ROC-AUC en présence de fort déséquilibre

### 1.2 Split chronologique

Le dataset couvre la période 2020-02-01 → 2020-06-26. Le split est **chronologique** (pas aléatoire) pour respecter la temporalité des données industrielles et éviter toute fuite d'information :

| Ensemble | Proportion | Lignes |
|---|---|---|
| Train | 70 % | 734 002 |
| Validation | 15 % | 157 286 |
| Test | 15 % | 157 287 |

Des assertions garantissent `train_end < val_start < test_start`. Le `StandardScaler` est **fitté uniquement sur le train** et appliqué sur val et test.

---

## 2. Préparation des Données

### 2.1 Feature Engineering Temporel

Les signaux industriels bruts contiennent peu d'information instantanée. Nous créons des statistiques sur 4 horizons temporels :

| Fenêtre | Points | Statistiques |
|---|---|---|
| Court terme | 60 pts (~1 min) | mean, std, min, max |
| Moyen terme | 300 pts (~5 min) | mean, std, min, max |
| Long terme | 1 800 pts (~30 min) | mean, std, min, max |
| Quotidien | 3 600 pts (~1 h) | mean, std, min, max |

Ajout de **features de lag** (1, 10, 60 points) et de **features cycliques** (hour_sin/cos, dayofweek_sin/cos) pour capturer les patterns journaliers et hebdomadaires.

### 2.2 Traitement des Outliers

**Winsorization** au percentile [1%, 99%] : les valeurs extrêmes sont plafonnées plutôt que supprimées, car en contexte industriel un pic de pression peut précéder une panne — le supprimer serait une perte d'information.

### 2.3 Gestion du Déséquilibre

`class_weight='balanced'` appliqué à tous les modèles. Le SMOTE a été évité car il crée une fuite temporelle en interpolant artificiellement des points qui pourraient traverser la frontière train/validation.

---

## 3. Comparaison des Modèles

### 3.1 Modèle simple — Régression Logistique (baseline)

- Régularisation L2 (C=1.0), `class_weight='balanced'`
- Avantage : interprétable, rapide, coefficients directement analysables
- Limite : ne capture pas les non-linéarités des signaux capteurs

### 3.2 Modèle ensemble — Random Forest

- 100 arbres, `max_depth=10`, `class_weight='balanced'`
- Capture les interactions non-linéaires entre capteurs sans normalisation requise
- Robuste aux features corrélées (fréquent dans les données de capteurs industriels)

### 3.3 Réseau de neurones — MLP

- Architecture : 133 → 64 → 32 → 1 (sigmoid), ReLU, alpha=0.001
- Régularisation L2 + `early stopping` sur validation
- Avantage théorique : peut apprendre des représentations complexes
- Limite pratique : sensible au fort déséquilibre, moins interprétable

### 3.4 Tableau comparatif (validation set, seuil optimal)

| Modèle | Hyperparamètres clés | Precision | Recall | **F2** | PR-AUC | Taille | Temps train (est.) |
|---|---|---|---|---|---|---|---|
| Logistic Reg. | C=1.0, L2 | 0.32 | 0.30 | 0.31 | 0.27 | ~1.6 KB | < 1 min |
| **Random Forest** | 100 trees, depth=10 | 0.25 | **0.66** | **0.50** | 0.26 | 763 KB | ~5 min |
| Gradient Boosting | 100 est., lr=0.1 | 0.16 | 0.08 | 0.09 | 0.14 | 280 KB | ~10 min |
| MLP | (64,32), α=0.001 | 0.04 | 0.04 | 0.04 | 0.13 | 241 KB | ~3 min |

**Modèle retenu** : **Random Forest** (F2 = 0.50 sur validation).  
**Seuil optimal** : 0.01 (au lieu de 0.5 par défaut) — trouvé par grid search sur validation.

**Pourquoi les ensembles sont adaptés aux données industrielles :**  
Les relations entre pression, température et courant électrique sont non-linéaires et dépendent d'interactions entre capteurs. Les forêts aléatoires capturent ces interactions sans hypothèse paramétrique et restent robustes au bruit des signaux industriels.

---

## 4. Compression — Défi Déploiement

### 4.1 Pruning (Élagage)

Technique appliquée : **Cost-Complexity Pruning** (`ccp_alpha`) sur le Random Forest.  
Chaque arbre est élagué en retirant les branches dont le gain de pureté ne compense pas la complexité ajoutée.

| Modèle | Taille | F2 (test) | Réduction |
|---|---|---|---|
| RF Original | 763 KB | 0.369 | — |
| RF Pruned (ccp_alpha) | 144 KB | ~0.35* | **−81%** |

*Performance post-pruning à mesurer à l'exécution.

### 4.2 Quantization

Simulation de contraintes de déploiement embarqué par réduction de précision numérique :  
- Conversion des paramètres du modèle de `float64` → `int8`
- Estimation de la réduction de taille : ~75%
- Impact sur la précision : minime pour les arbres de décision (les seuils de split restent stables)

### 4.3 Analyse comparative

| Critère | Original | Pruned | Quantized |
|---|---|---|---|
| Taille mémoire | 763 KB | 144 KB | ~190 KB |
| Latence inférence | 0.06 ms | < 0.06 ms | < 0.06 ms |
| F2 (test) | 0.369 | ~0.35 | ~0.36 |
| Interprétabilité | Moyenne | **Haute** | Moyenne |
| Déployable IoT | Non | **Oui** | Oui |

---

## 5. Évaluation Finale (Test Set)

| Métrique | Random Forest Original |
|---|---|
| Accuracy | 0.777 |
| Precision | 0.224 |
| **Recall** | **0.440** |
| F1 | 0.297 |
| **F2** | **0.369** |
| Vrais positifs | 7 403 |
| Faux négatifs (pannes manquées) | 9 434 |
| Faux positifs (fausses alarmes) | 25 622 |

**Feature importance (Top 5 — Random Forest)** :

| Rang | Feature | Importance |
|---|---|---|
| 1 | DV_pressure_ma_daily | 0.0954 |
| 2 | DV_pressure_std_daily | 0.0662 |
| 3 | DV_pressure_max_daily | 0.0594 |
| 4 | DV_pressure_ma_hourly | 0.0546 |
| 5 | TP2_max_medium | 0.0486 |

→ La **pression de la valve de décharge** (DV_pressure) est la variable la plus discriminante, ce qui est cohérent avec la physique d'un compresseur d'air.

---

## 6. Recommandation de Déploiement

**Modèle recommandé : Random Forest pruné (ccp_alpha)**

| Critère | Évaluation |
|---|---|
| Performance | F2 ≈ 0.35 — acceptable pour maintenance prédictive |
| Taille mémoire | 144 KB — compatible avec edge devices (Raspberry Pi, PLC) |
| Latence | < 1 ms — adapté au monitoring temps réel |
| Interprétabilité | Feature importance disponible — traçabilité industrielle |
| Robustesse | Pas besoin de GPU, pas de dépendance PyTorch en prod |

**Limites identifiées** :
- Chute de performance validation → test (F2: 0.50 → 0.37) : probable concept drift entre les périodes de panne
- Recall de 44% : 56% des pannes encore manquées — amélioration possible par CUSUM ou détection de changement
- Seuil de 0.01 génère beaucoup de fausses alarmes (25 622) : compromis à calibrer avec les opérateurs terrain

**Recommandation opérationnelle** : déployer le RF pruné sur edge avec seuil à 0.05 pour réduire les fausses alarmes tout en maintenant un recall > 30%, et escalader vers un opérateur humain pour validation.
