# STEP 3b: LABEL CREATION
"""
Crée les labels pour la maintenance prédictive.
Les pannes dans MetroPT-3 sont connues, on crée des labels binaires.
"""

import pandas as pd
import numpy as np


# Périodes de panne connues dans MetroPT-3 (extraites du dataset)
FAILURE_PERIODS = [
    ('2020-04-18 00:00:00', '2020-04-18 23:59:00'),
    ('2020-05-29 23:30:00', '2020-05-30 06:00:00'),
    ('2020-06-05 10:00:00', '2020-06-07 14:30:00'),
    ('2020-07-15 14:30:00', '2020-07-15 19:00:00'),
]


def create_labels(df, failure_periods=FAILURE_PERIODS, warning_hours=24):
    """
    Crée les labels pour la maintenance prédictive.
    
    Args:
        df: DataFrame avec index temporel
        failure_periods: Liste des périodes de panne
        warning_hours: Heures avant panne pour warning (maintenance prédictive)
        
    Returns:
        DataFrame avec colonne 'label' (0=normal, 1=anomalie/panne)
    """
    print("\n" + "="*60)
    print("STEP 3b: LABEL CREATION")
    print("="*60)
    
    df = df.copy()
    
    # Initialiser tous les labels à 0 (normal)
    df['label'] = 0
    
    print(f"\n[OK] Periodes de panne connues: {len(failure_periods)}")
    
    # 1. Marquer les périodes de panne comme anomalie (label=1)
    for start, end in failure_periods:
        mask = (df.index >= start) & (df.index <= end)
        df.loc[mask, 'label'] = 1
        n_failures = mask.sum()
        print(f"  Panne {start[:10]}: {n_failures} points")
    
    # 2. Fenêtre de warning avant panne (maintenance prédictive)
    # Les 24h avant une panne sont aussi importantes à détecter
    for start, _ in failure_periods:
        warning_start = pd.Timestamp(start) - pd.Timedelta(hours=warning_hours)
        mask_warning = (df.index >= warning_start) & (df.index < start)
        df.loc[mask_warning, 'label'] = 1  # Warning = anomalie
        n_warning = mask_warning.sum()
        if n_warning > 0:
            print(f"  Warning 24h avant {start[:10]}: {n_warning} points")
    
    # Statistiques détaillées
    n_anomalies = (df['label'] == 1).sum()
    n_normal = (df['label'] == 0).sum()
    
    print(f"\n[OK] Distribution des labels:")
    print(f"  Normal:   {n_normal} ({100*n_normal/len(df):.2f}%)")
    print(f"  Anomalie: {n_anomalies} ({100*n_anomalies/len(df):.2f}%)")
    
    # Calculer l'imbalance ratio
    if n_anomalies > 0:
        imbalance_ratio = n_normal / n_anomalies
        print(f"\n[WARN] Imbalance ratio: {imbalance_ratio:.1f}:1 (normal:anomaly)")
        
        if imbalance_ratio > 100:
            print("   -> Déséquilibre EXTRÊME: SMOTE ou class_weight='balanced' OBLIGATOIRE")
        elif imbalance_ratio > 10:
            print("   -> Déséquilibre important: class_weight='balanced' recommandé")
        else:
            print("   -> Déséquilibre modéré: gérable")
    
    return df


if __name__ == "__main__":
    from data_loading import load_data
    df = load_data('../MetroPT3(AirCompressor)(in).csv')
    df_labeled = create_labels(df)
    print(f"\nVérification:")
    print(df_labeled['label'].value_counts())
