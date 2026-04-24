# STEP 1: DATA LOADING
"""
Charge les données depuis un fichier CSV avec optimisations.
"""

import os
import pandas as pd


def load_data(filepath):
    """
    Charge les données avec parsing de dates et optimisation mémoire.
    
    Args:
        filepath: Chemin vers le fichier CSV
        
    Returns:
        DataFrame pandas avec index temporel
    
    Raises:
        FileNotFoundError: Si le fichier n'existe pas
    """
    print("\n" + "="*60)
    print("STEP 1: DATA LOADING")
    print("="*60)
    
    # Vérifier l'existence du fichier
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Le fichier {filepath} n'existe pas.")
    
    # Afficher la taille du fichier
    file_size_mb = os.path.getsize(filepath) / (1024 * 1024)
    print(f"[INFO] Taille du fichier: {file_size_mb:.2f} MB")
    
    # Lire un échantillon pour voir les colonnes
    sample = pd.read_csv(filepath, nrows=5)
    print(f"Colonnes trouvées: {list(sample.columns)}")
    
    # Déterminer les dtypes optimaux pour économer mémoire
    dtypes = {}
    for col in sample.columns:
        if 'time' not in col.lower() and 'date' not in col.lower():
            if sample[col].dtype == 'float64':
                dtypes[col] = 'float32'
            elif sample[col].dtype == 'int64':
                dtypes[col] = 'int8'
    
    # Charger avec parsing de dates si colonne timestamp existe
    date_cols = [col for col in sample.columns if 'time' in col.lower() or 'date' in col.lower()]
    
    if date_cols:
        print(f"[OK] Colonne date detectee: {date_cols[0]}")
        df = pd.read_csv(filepath, parse_dates=[date_cols[0]], dtype=dtypes)
        df.set_index(date_cols[0], inplace=True)
    else:
        df = pd.read_csv(filepath, dtype=dtypes)
        # Creer un index temporel si pas de colonne date (1Hz = 1 seconde)
        df.index = pd.date_range(start='2020-01-01', periods=len(df), freq='S')
    
    # Afficher l'utilisation mémoire
    mem_usage_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)
    print(f"[INFO] Utilisation mémoire: {mem_usage_mb:.2f} MB")
    
    print(f"[OK] Donnees chargees: {df.shape[0]} lignes, {df.shape[1]} colonnes")
    print(f"[OK] Periode: {df.index[0]} a {df.index[-1]}")
    
    return df


if __name__ == "__main__":
    df = load_data('../MetroPT3(AirCompressor)(in).csv')
    print(df.head())
