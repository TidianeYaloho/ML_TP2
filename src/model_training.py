# STEP 6: MODEL TRAINING
"""
Entraînement des modèles avec gestion du déséquilibre des classes.
Utilise class_weight='balanced' (PAS de SMOTE pour éviter fuite temporelle).
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
# SMOTE removed - using class_weight instead to avoid temporal leakage

SEED = 42
np.random.seed(SEED)


def train_models(X_train, y_train):
    """
    Entraîne 4 modèles avec gestion du déséquilibre.
    NOTE: SMOTE disabled to avoid temporal leakage.
    Using class_weight='balanced' instead.
    
    Args:
        X_train: Features train
        y_train: Target train
        
    Returns:
        Dict des modèles entraînés
    """
    print("\n" + "="*60)
    print("STEP 6: MODEL TRAINING")
    print("="*60)
    
    # Vérifier le déséquilibre
    unique, counts = np.unique(y_train, return_counts=True)
    print(f"\n--- Distribution des classes (train) ---")
    for u, c in zip(unique, counts):
        print(f"  Classe {u}: {c} ({100*c/len(y_train):.1f}%)")
    
    # NOTE: SMOTE is NOT used to avoid temporal leakage
    # Using class_weight='balanced' instead
    # class_weight handles imbalance without creating synthetic samples
    
    models = {}
    
    # 1. Logistic Regression avec class_weight
    print("\n--- 1. Logistic Regression (class_weight='balanced') ---")
    models['LogisticRegression'] = LogisticRegression(
        max_iter=1000, 
        random_state=SEED,
        class_weight='balanced'  # Gestion du déséquilibre
    )
    models['LogisticRegression'].fit(X_train, y_train)
    print("[OK] Entraine")
    
    # 2. Random Forest avec class_weight
    print("\n--- 2. Random Forest (class_weight='balanced') ---")
    models['RandomForest'] = RandomForestClassifier(
        n_estimators=100, 
        max_depth=10, 
        random_state=SEED, 
        n_jobs=-1,
        class_weight='balanced'  # Gestion du déséquilibre
    )
    models['RandomForest'].fit(X_train, y_train)
    print("[OK] Entraine")
    
    # 3. Gradient Boosting avec scale_pos_weight (plus agressif)
    print("\n--- 3. Gradient Boosting ---")
    # Calculer scale_pos_weight pour GB
    if len(unique) == 2:
        scale_pos_weight = counts[0] / counts[1] if counts[1] > 0 else 1
    else:
        scale_pos_weight = 1
    
    # AMÉLIORATION: Utiliser sample_weight pour un meilleur contrôle
    sample_weights = np.ones(len(y_train))
    sample_weights[y_train == 1] = scale_pos_weight  # Plus de poids aux anomalies
    
    models['GradientBoosting'] = GradientBoostingClassifier(
        n_estimators=100, 
        max_depth=5, 
        random_state=SEED,
        learning_rate=0.1
    )
    models['GradientBoosting'].fit(X_train, y_train, sample_weight=sample_weights)
    print(f"[OK] Entraine (scale_pos_weight={scale_pos_weight:.2f})")
    
    # 4. MLP (sklearn)
    print("\n--- 4. MLP Neural Network ---")
    from sklearn.neural_network import MLPClassifier
    models['MLP'] = MLPClassifier(
        hidden_layer_sizes=(64, 32), 
        max_iter=500, 
        random_state=SEED,
        early_stopping=True,
        validation_fraction=0.1
    )
    models['MLP'].fit(X_train, y_train)
    print("[OK] Entraine")

    print(f"\n[OK] {len(models)} modeles entraines avec gestion du desequilibre")
    
    return models


if __name__ == "__main__":
    from data_loading import load_data
    from data_split import split_data
    from feature_scaling import scale_features
    
    df = load_data('../MetroPT3(AirCompressor)(in).csv')
    X_train, X_val, X_test, y_train, y_val, y_test, features = split_data(df, 'label')
    X_train_s, X_val_s, X_test_s, scaler = scale_features(X_train, X_val, X_test)
    models = train_models(X_train_s, y_train, use_smote=True)
