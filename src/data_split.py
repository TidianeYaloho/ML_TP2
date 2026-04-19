# STEP 4: DATA SPLIT
"""
Division chronologique avec vérification anti-fuite temporelle.
"""

import numpy as np

SEED = 42
np.random.seed(SEED)

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15


def check_label_distribution(y_train, y_val, y_test, split_names=['Train', 'Val', 'Test']):
    """
    Vérifie la distribution des labels dans chaque split.
    Important pour détecter si une période ne contient que des normaux.
    """
    print("\n[CHECK] DISTRIBUTION DES LABELS PAR SPLIT:")

    splits = [y_train, y_val, y_test]
    for name, y in zip(split_names, splits):
        unique, counts = np.unique(y, return_counts=True)
        print(f"\n  {name}:")
        for label, count in zip(unique, counts):
            pct = 100 * count / len(y)
            print(f"    Classe {label}: {count} ({pct:.2f}%)")

        # ALERTE si un split ne contient qu'une seule classe
        if len(unique) == 1:
            print(f"    [X] ATTENTION: Le split {name} ne contient qu'UNE SEULE classe!")
            print(f"        Cela peut causer des problèmes lors de l'entraînement.")


def split_data(df, target_col, train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO, test_ratio=TEST_RATIO,
               stratify_by_period=False, min_samples_per_class=100):
    """
    Division chronologique avec vérifications avancées.

    Args:
        df: DataFrame pandas avec index temporel
        target_col: Nom de la colonne cible
        train_ratio, val_ratio, test_ratio: Proportions
        stratify_by_period: Si True, vérifie qu'il y a des anomalies dans chaque période
        min_samples_per_class: Nombre minimum d'échantillons par classe requis
    """
    print("\n" + "="*60)
    print("STEP 4: DATA SPLIT")
    print("="*60)

    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Les ratios doivent sommer à 1"

    # Features et target
    feature_cols = [col for col in df.columns if col != target_col]
    X = df[feature_cols]
    y = df[target_col]

    # Vérifier qu'il y a assez d'échantillons par classe
    unique, counts = np.unique(y, return_counts=True)
    print(f"\n[CHECK] Distribution globale:")
    for label, count in zip(unique, counts):
        print(f"  Classe {label}: {count}")
        if count < min_samples_per_class:
            print(f"  [WARN] Moins de {min_samples_per_class} échantillons pour la classe {label}")
    
    # Split chronologique
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    
    X_train = X.iloc[:train_end]
    y_train = y.iloc[:train_end]
    X_val = X.iloc[train_end:val_end]
    y_val = y.iloc[train_end:val_end]
    X_test = X.iloc[val_end:]
    y_test = y.iloc[val_end:]
    
    print(f"\n[OK] Split effectues:")
    print(f"  Train: {len(X_train)} ({100*train_ratio:.0f}%)")
    print(f"  Val:   {len(X_val)} ({100*val_ratio:.0f}%)")
    print(f"  Test:  {len(X_test)} ({100*test_ratio:.0f}%)")

    # VERIFICATION CRITIQUE : Pas de fuite temporelle
    print("\n[LOCK] VERIFICATION ANTI-FUITE TEMPORELLE:")

    if hasattr(X_train.index, 'max') and hasattr(X_val.index, 'min'):
        train_end_time = X_train.index.max()
        val_start_time = X_val.index.min()
        val_end_time = X_val.index.max()
        test_start_time = X_test.index.min()

        print(f"  Train fin:    {train_end_time}")
        print(f"  Val debut:    {val_start_time}")
        print(f"  Val fin:      {val_end_time}")
        print(f"  Test debut:   {test_start_time}")

        # Assertions CRITIQUES
        assert train_end_time < val_start_time, "[X] FUITE TEMPORELLE: train apres val!"
        assert val_end_time < test_start_time, "[X] FUITE TEMPORELLE: val apres test!"

        print("  [OK] PAS DE FUITE TEMPORELLE DETECTEE")
    else:
        print("  [WARN] Index non temporel - verification impossible")

    # Vérifier la distribution des labels
    check_label_distribution(y_train.values, y_val.values, y_test.values)

    # Si stratify_by_period, vérifier qu'il y a des anomalies partout
    if stratify_by_period and len(unique) > 1:
        if len(np.unique(y_train)) < 2:
            print("\n[X] ATTENTION: Train ne contient qu'une seule classe!")
            print("    Envisagez d'ajuster les ratios pour avoir des anomalies dans train.")
        if len(np.unique(y_val)) < 2:
            print("\n[WARN] Validation ne contient qu'une seule classe")
            print("    Cela peut affecter la sélection du modèle.")

    print(f"\n[OK] Features: {len(feature_cols)} colonnes")
    print(f"[OK] Target: '{target_col}'")

    return X_train.values, X_val.values, X_test.values, y_train.values, y_val.values, y_test.values, feature_cols


if __name__ == "__main__":
    from data_loading import load_data
    df = load_data('../MetroPT3(AirCompressor)(in).csv')
    X_train, X_val, X_test, y_train, y_val, y_test, features = split_data(df, 'label')
