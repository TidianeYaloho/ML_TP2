# STEP 2: DATA EXPLORATION
"""
Analyse exploratoire des données.
"""

import pandas as pd
import numpy as np


def explore_data(df):
    """
    Analyse exploratoire.
    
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


if __name__ == "__main__":
    from data_loading import load_data
    df = load_data('../MetroPT3(AirCompressor)(in).csv')
    explore_data(df)
