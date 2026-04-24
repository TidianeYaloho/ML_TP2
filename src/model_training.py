# STEP 6: MODEL TRAINING
"""
Entraînement des modèles avec gestion du déséquilibre des classes.
Utilise class_weight='balanced' (PAS de SMOTE pour éviter fuite temporelle).
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
import time
import pickle
import os

SEED = 42
np.random.seed(SEED)


def train_models(X_train, y_train, model_config=None, save_models=True, models_path='models/'):
    """
    Entraîne 4 modèles avec gestion du déséquilibre et mesure du temps d'entraînement.

    Args:
        X_train: Features train
        y_train: Target train
        model_config: Dict optionnel pour spécifier les hyperparamètres
        save_models: Si True, sauvegarde les modèles
        models_path: Chemin pour sauvegarder les modèles

    Returns:
        Dict des modèles entraînés avec métadonnées
    """
    print("\n" + "="*60)
    print("STEP 6: MODEL TRAINING")
    print("="*60)

    # Vérifier le déséquilibre
    unique, counts = np.unique(y_train, return_counts=True)
    print(f"\n--- Distribution des classes (train) ---")
    for u, c in zip(unique, counts):
        print(f"  Classe {u}: {c} ({100*c/len(y_train):.1f}%)")

    # Calculer l'imbalance ratio
    if len(unique) == 2:
        imbalance_ratio = counts[0] / counts[1] if counts[1] > 0 else 1
        print(f"\n[INFO] Imbalance ratio: {imbalance_ratio:.1f}:1")

    # NOTE IMPORTANTE: SMOTE is NOT used to avoid temporal leakage
    print("\n[STRATEGIE] Gestion du déséquilibre:")
    print("  - class_weight='balanced' pour LR, RF")
    print("  - sample_weight pour GB (plus flexible)")
    print("  - Pas de SMOTE (évite fuite temporelle)")

    models = {}
    training_stats = {}

    # Créer le dossier models
    if save_models:
        os.makedirs(models_path, exist_ok=True)
    
    # 1. Logistic Regression
    print("\n--- 1. Logistic Regression (class_weight='balanced') ---")
    start_time = time.time()

    lr_params = model_config.get('logistic_regression', {}) if model_config else {}
    models['LogisticRegression'] = LogisticRegression(
        max_iter=lr_params.get('max_iter', 1000),
        C=lr_params.get('C', 1.0),
        penalty=lr_params.get('penalty', 'l2'),
        solver=lr_params.get('solver', 'lbfgs'),
        random_state=SEED,
        class_weight='balanced'
    )
    models['LogisticRegression'].fit(X_train, y_train)

    training_time = time.time() - start_time
    training_stats['LogisticRegression'] = {
        'training_time': training_time,
        'n_features': X_train.shape[1],
        'n_samples': len(X_train)
    }
    print(f"[OK] Entraîné en {training_time:.2f}s")

    # Afficher les coefficients les plus importants
    if hasattr(models['LogisticRegression'], 'coef_'):
        top_features_idx = np.argsort(np.abs(models['LogisticRegression'].coef_[0]))[-5:]
        print(f"[INFO] Top 5 features importantes (indices): {top_features_idx}")

    # 2. Random Forest
    print("\n--- 2. Random Forest (class_weight='balanced') ---")
    start_time = time.time()

    rf_params = model_config.get('random_forest', {}) if model_config else {}
    models['RandomForest'] = RandomForestClassifier(
        n_estimators=rf_params.get('n_estimators', 100),
        max_depth=rf_params.get('max_depth', 10),
        min_samples_split=rf_params.get('min_samples_split', 5),
        min_samples_leaf=rf_params.get('min_samples_leaf', 2),
        random_state=SEED,
        n_jobs=-1,
        class_weight='balanced'
    )
    models['RandomForest'].fit(X_train, y_train)

    training_time = time.time() - start_time
    training_stats['RandomForest'] = {
        'training_time': training_time,
        'n_estimators': models['RandomForest'].n_estimators,
        'max_depth': models['RandomForest'].max_depth,
        'n_features': X_train.shape[1]
    }
    print(f"[OK] Entraîné en {training_time:.2f}s")

    # Afficher l'importance des features
    if hasattr(models['RandomForest'], 'feature_importances_'):
        top_features_idx = np.argsort(models['RandomForest'].feature_importances_)[-5:]
        top_importances = models['RandomForest'].feature_importances_[top_features_idx]
        print(f"[INFO] Top 5 features importantes:")
        for idx, imp in zip(top_features_idx, top_importances):
            print(f"      Feature {idx}: {imp:.4f}")

    # 3. Gradient Boosting
    print("\n--- 3. Gradient Boosting (sample_weight) ---")

    # Calculer sample_weight
    if len(unique) == 2:
        scale_pos_weight = counts[0] / counts[1] if counts[1] > 0 else 1
    else:
        scale_pos_weight = 1

    sample_weights = np.ones(len(y_train))
    sample_weights[y_train == 1] = scale_pos_weight

    start_time = time.time()

    gb_params = model_config.get('gradient_boosting', {}) if model_config else {}
    models['GradientBoosting'] = GradientBoostingClassifier(
        n_estimators=gb_params.get('n_estimators', 100),
        max_depth=gb_params.get('max_depth', 5),
        learning_rate=gb_params.get('learning_rate', 0.1),
        subsample=gb_params.get('subsample', 1.0),  # Sous-échantillonnage pour régularisation
        random_state=SEED
    )
    models['GradientBoosting'].fit(X_train, y_train, sample_weight=sample_weights)

    training_time = time.time() - start_time
    training_stats['GradientBoosting'] = {
        'training_time': training_time,
        'n_estimators': models['GradientBoosting'].n_estimators,
        'max_depth': models['GradientBoosting'].max_depth,
        'scale_pos_weight': scale_pos_weight
    }
    print(f"[OK] Entraîné en {training_time:.2f}s (scale_pos_weight={scale_pos_weight:.2f})")

    # 4. MLP (sklearn)
    print("\n--- 4. MLP Neural Network ---")
    start_time = time.time()

    mlp_params = model_config.get('mlp', {}) if model_config else {}
    models['MLP'] = MLPClassifier(
        hidden_layer_sizes=mlp_params.get('hidden_layer_sizes', (64, 32)),
        activation=mlp_params.get('activation', 'relu'),
        alpha=mlp_params.get('alpha', 0.001),  # L2 regularization
        learning_rate=mlp_params.get('learning_rate', 'adaptive'),
        max_iter=mlp_params.get('max_iter', 500),
        random_state=SEED,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10,  # Patience pour early stopping
        verbose=False  # Désactiver logs verbeux
    )
    models['MLP'].fit(X_train, y_train)

    training_time = time.time() - start_time
    training_stats['MLP'] = {
        'training_time': training_time,
        'hidden_layers': models['MLP'].hidden_layer_sizes,
        'n_iter': models['MLP'].n_iter_,  # Nombre d'itérations effectuées
        'n_layers': models['MLP'].n_layers_
    }
    print(f"[OK] Entraîné en {training_time:.2f}s")
    print(f"[INFO] Convergence après {models['MLP'].n_iter_} itérations")

    # Sauvegarder les modèles
    if save_models:
        print(f"\n[SAVE] Sauvegarde des modèles dans '{models_path}':")
        for name, model in models.items():
            model_file = os.path.join(models_path, f'{name.lower()}_original.pkl')
            with open(model_file, 'wb') as f:
                pickle.dump(model, f)

            # Mesurer la taille du modèle
            model_size_mb = os.path.getsize(model_file) / (1024 * 1024)
            training_stats[name]['model_size_mb'] = model_size_mb
            print(f"  {name}: {model_file} ({model_size_mb:.2f} MB)")

    # Résumé des temps d'entraînement
    print(f"\n[SUMMARY] {len(models)} modèles entraînés:")
    total_time = sum(s['training_time'] for s in training_stats.values())
    print(f"  Temps total: {total_time:.2f}s")
    print(f"\n  Détails par modèle:")
    for name, stats in training_stats.items():
        print(f"    {name}:")
        print(f"      - Temps: {stats['training_time']:.2f}s")
        if 'model_size_mb' in stats:
            print(f"      - Taille: {stats['model_size_mb']:.2f} MB")

    # Attacher les stats aux modèles pour traçabilité
    for name in models:
        models[name].training_stats_ = training_stats[name]

    return models


if __name__ == "__main__":
    from data_loading import load_data
    from data_split import split_data
    from feature_scaling import scale_features
    
    df = load_data('../MetroPT3(AirCompressor)(in).csv')
    X_train, X_val, X_test, y_train, y_val, y_test, features = split_data(df, 'label')
    X_train_s, X_val_s, X_test_s, scaler = scale_features(X_train, X_val, X_test)
    models = train_models(X_train_s, y_train, use_smote=True)
