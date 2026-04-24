# STEP 2: DATA EXPLORATION
"""
Analyse exploratoire des données avec visualisations.
"""

import pandas as pd
import numpy as np


def explore_data(df):
    """
    Analyse exploratoire avec classification des capteurs et détection de problèmes.
    
    Args:
        df: DataFrame pandas
    """
    print("\n" + "="*60)
    print("STEP 2: DATA EXPLORATION")
    print("="*60)
    
    # Colonnes et types
    print("\n--- Colonnes ---")
    print(df.columns.tolist())
    
    print("\n--- Types de données ---")
    print(df.dtypes)
    
    # Valeurs manquantes
    print("\n--- Valeurs manquantes ---")
    missing = df.isnull().sum()
    if missing.sum() > 0:
        print(missing[missing > 0])
    else:
        print("Aucune valeur manquante")
    
    # Statistiques
    print("\n--- Statistiques ---")
    print(df.describe())
    
    # Classifier les capteurs analogiques vs digitaux
    print("\n--- Classification des capteurs ---")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    analog_sensors = []
    digital_sensors = []
    
    for col in numeric_cols:
        unique_vals = df[col].nunique()
        if unique_vals <= 2:
            digital_sensors.append(col)
        else:
            analog_sensors.append(col)
    
    print(f"Capteurs analogiques ({len(analog_sensors)}): {analog_sensors[:5]}...")  # Afficher 5 premiers
    print(f"Capteurs digitaux ({len(digital_sensors)}): {digital_sensors}")
    
    # Identifier les corrélations fortes pour détecter la multicolinéarité
    print("\n--- Corrélations fortes (|r| > 0.9) ---")
    corr_matrix = df[numeric_cols].corr()
    
    strong_corr = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            if abs(corr_matrix.iloc[i, j]) > 0.9:
                strong_corr.append((
                    corr_matrix.columns[i],
                    corr_matrix.columns[j],
                    corr_matrix.iloc[i, j]
                ))
    
    if strong_corr:
        print("Paires fortement corrélées (risque de multicolinéarité):")
        for col1, col2, r in strong_corr[:10]:  # Afficher max 10
            print(f"  {col1} <-> {col2}: r={r:.3f}")
    else:
        print("Aucune corrélation forte détectée")
    
    # Détecter les capteurs constants ou quasi-constants
    print("\n--- Capteurs constants ou quasi-constants ---")
    constant_found = False
    for col in numeric_cols:
        if df[col].std() < 1e-6:
            print(f"  {col}: CONSTANT (std={df[col].std():.2e})")
            constant_found = True
        elif df[col].nunique() / len(df) < 0.01:
            print(f"  {col}: QUASI-CONSTANT ({df[col].nunique()} valeurs)")
            constant_found = True
    
    if not constant_found:
        print("Aucun capteurs constants détectés")


if __name__ == "__main__":
    from data_loading import load_data
    df = load_data('../MetroPT3(AirCompressor)(in).csv')
    explore_data(df)
