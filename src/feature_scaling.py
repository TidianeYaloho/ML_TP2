# STEP 5: FEATURE SCALING
"""
Mise à l'échelle des features avec sauvegarde pour déploiement.
"""

from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
import pickle
import os
import numpy as np


def scale_features(X_train, X_val, X_test, method='standard', save_scaler=True, scaler_path='models/'):
    """
    Mise à l'échelle avec sauvegarde du scaler pour déploiement.

    Args:
        X_train: Données train
        X_val: Données validation
        X_test: Données test
        method: 'standard', 'minmax', ou 'robust'
        save_scaler: Si True, sauvegarde le scaler pour déploiement
        scaler_path: Chemin pour sauvegarder le scaler

    Returns:
        X_train_scaled, X_val_scaled, X_test_scaled, scaler
    """
    print("\n" + "="*60)
    print("STEP 5: FEATURE SCALING")
    print("="*60)

    # Support pour RobustScaler (résistant aux outliers)
    if method == 'standard':
        scaler = StandardScaler()
        print("[INFO] StandardScaler: moyenne=0, écart-type=1")
    elif method == 'minmax':
        scaler = MinMaxScaler()
        print("[INFO] MinMaxScaler: min=0, max=1")
    elif method == 'robust':
        scaler = RobustScaler()
        print("[INFO] RobustScaler: médiane=0, IQR=1 (résistant aux outliers)")
    else:
        raise ValueError(f"Méthode '{method}' non reconnue. Utilisez 'standard', 'minmax' ou 'robust'")

    # Afficher les statistiques avant scaling
    print(f"\n[STATS] Avant scaling (train):")
    print(f"  Moyenne: min={X_train.mean(axis=0).min():.2f}, max={X_train.mean(axis=0).max():.2f}")
    print(f"  Std: min={X_train.std(axis=0).min():.2f}, max={X_train.std(axis=0).max():.2f}")

    # Fit sur train uniquement (CRITIQUE pour éviter data leakage)
    scaler.fit(X_train)

    # Transform sur tous
    X_train_scaled = scaler.transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # Vérifier que le scaling a bien fonctionné
    print(f"\n[STATS] Après scaling (train):")
    print(f"  Moyenne: min={X_train_scaled.mean(axis=0).min():.2f}, max={X_train_scaled.mean(axis=0).max():.2f}")
    print(f"  Std: min={X_train_scaled.std(axis=0).min():.2f}, max={X_train_scaled.std(axis=0).max():.2f}")

    # Vérifier la cohérence entre train/val/test (distribution shift)
    val_mean_diff = np.abs(X_val_scaled.mean(axis=0) - X_train_scaled.mean(axis=0)).max()
    test_mean_diff = np.abs(X_test_scaled.mean(axis=0) - X_train_scaled.mean(axis=0)).max()

    print(f"\n[CHECK] Distribution shift:")
    print(f"  Val vs Train (diff moyenne max): {val_mean_diff:.3f}")
    print(f"  Test vs Train (diff moyenne max): {test_mean_diff:.3f}")

    if val_mean_diff > 1.0 or test_mean_diff > 1.0:
        print(f"  [WARN] Distribution shift important détecté!")
        print(f"        Les données val/test sont très différentes de train.")
        print(f"        Cela peut affecter les performances du modèle.")

    # Sauvegarder le scaler pour déploiement
    if save_scaler:
        os.makedirs(scaler_path, exist_ok=True)
        scaler_file = os.path.join(scaler_path, f'scaler_{method}.pkl')
        with open(scaler_file, 'wb') as f:
            pickle.dump(scaler, f)
        print(f"\n[OK] Scaler sauvegardé: {scaler_file}")
        print(f"     Pour déploiement: scaler = pickle.load(open('{scaler_file}', 'rb'))")

    print(f"\n[OK] Scaler: {method}")
    print(f"[OK] Shape: {X_train_scaled.shape}")

    return X_train_scaled, X_val_scaled, X_test_scaled, scaler


if __name__ == "__main__":
    from data_loading import load_data
    from data_split import split_data
    
    df = load_data('../MetroPT3(AirCompressor)(in).csv')
    X_train, X_val, X_test, y_train, y_val, y_test, features = split_data(df, 'target')
    X_train_s, X_val_s, X_test_s, scaler = scale_features(X_train, X_val, X_test)
