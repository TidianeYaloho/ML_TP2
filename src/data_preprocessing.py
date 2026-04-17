# STEP 3: DATA PREPROCESSING
"""
Prétraitement des données avec Winsorization au lieu de suppression d'outliers.
"""

import numpy as np


def preprocess_data(df, target_col='label'):
    """
    Prétraitement avec Winsorization (plafonnement) au lieu de suppression.
    
    Args:
        df: DataFrame pandas
        target_col: Nom de la colonne cible
    """
    print("\n" + "="*60)
    print("STEP 3: DATA PREPROCESSING")
    print("="*60)
    
    # Colonnes numériques (features seulement, pas la target)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if target_col in numeric_cols:
        numeric_cols.remove(target_col)
    
    print(f"\n[OK] Traitement de {len(numeric_cols)} features numeriques")

    # Winsorization au lieu de suppression d'outliers
    # Plafonne les valeurs extrêmes au 1er et 99ème percentile
    print("\n--- Winsorization (1er-99ème percentile) ---")
    
    for col in numeric_cols[:5]:  # Limiter aux 5 premières colonnes
        lower = df[col].quantile(0.01)
        upper = df[col].quantile(0.99)
        
        # Compter les outliers avant
        outliers_before = ((df[col] < lower) | (df[col] > upper)).sum()
        
        # Appliquer Winsorization
        df[col] = df[col].clip(lower, upper)
        
        print(f"{col}: {outliers_before} valeurs plafonnées")
    
    # Vérifier les NaN
    nan_count = df.isnull().sum().sum()
    if nan_count > 0:
        print(f"\n[OK] {nan_count} valeurs NaN detectees - remplissage par forward fill")
        df = df.fillna(method='ffill').fillna(method='bfill')
    
    return df


if __name__ == "__main__":
    from data_loading import load_data
    df = load_data('../MetroPT3(AirCompressor)(in).csv')
    df = preprocess_data(df, 'label')
