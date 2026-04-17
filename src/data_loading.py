# STEP 1: DATA LOADING
"""
Charge les données depuis un fichier CSV avec optimisations.
"""

import pandas as pd


def load_data(filepath):
    """
    Charge les données avec parsing de dates.
    
    Args:
        filepath: Chemin vers le fichier CSV
        
    Returns:
        DataFrame pandas avec index temporel
    """
    print("\n" + "="*60)
    print("STEP 1: DATA LOADING")
    print("="*60)
    
    # Essayer de trouver la colonne timestamp
    # Lire d'abord un échantillon pour voir les colonnes
    sample = pd.read_csv(filepath, nrows=5)
    print(f"Colonnes trouvées: {list(sample.columns)}")
    
    # Charger avec parsing de dates si colonne timestamp existe
    date_cols = [col for col in sample.columns if 'time' in col.lower() or 'date' in col.lower()]
    
    if date_cols:
        print(f"[OK] Colonne date detectee: {date_cols[0]}")
        df = pd.read_csv(filepath, parse_dates=[date_cols[0]])
        df.set_index(date_cols[0], inplace=True)
    else:
        df = pd.read_csv(filepath)
        # Creer un index temporel si pas de colonne date
        df.index = pd.date_range(start='2020-01-01', periods=len(df), freq='min')

    print(f"[OK] Donnees chargees: {df.shape[0]} lignes, {df.shape[1]} colonnes")
    print(f"[OK] Periode: {df.index[0]} a {df.index[-1]}")
    
    return df


if __name__ == "__main__":
    df = load_data('../MetroPT3(AirCompressor)(in).csv')
    print(df.head())
