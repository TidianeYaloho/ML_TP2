# STEP 2b: TEMPORAL FEATURES (Business Adapted)
"""
Features temporelles avec fenêtres adaptées au contexte métier.
"""

import pandas as pd
import numpy as np

# Fenêtres adaptées au contexte industriel (données seconde par seconde)
# Choix des fenêtres optimisé pour la détection précoce de pannes
WINDOWS = {
    'short': 60,       # 1 minute : réactions rapides du système
    'medium': 300,     # 5 minutes : tendances locales (réduit de 10min)
    'long': 1800,      # 30 minutes : contexte opérationnel (réduit de 1h)
    'daily': 3600     # 1 heure : cycles horaires (réduit de 24h)
}


def create_temporal_features(df):
    """
    Crée des features temporelles avec fenêtres métier.
    
    Args:
        df: DataFrame avec index temporel
        
    Returns:
        DataFrame avec nouvelles features
    """
    print("\n" + "="*60)
    print("STEP 2b: TEMPORAL FEATURES (Business Windows)")
    print("="*60)
    
    df_features = df.copy()
    
    # Colonnes numériques (capteurs)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    print(f"\n[OK] Fenetres temporelles metier (ameliorees pour detection precoce):")
    for name, w in WINDOWS.items():
        duration = "1min" if w == 60 else "5min" if w == 300 else "30min" if w == 1800 else "1h"
        print(f"  {name}: {w} points ({duration})")
    
    # Features temporelles pour chaque capteur
    for col in numeric_cols[:5]:  # Limiter aux 5 premiers capteurs
        print(f"\n  {col}:")
        
        for name, window in WINDOWS.items():
            # Moyenne mobile
            df_features[f'{col}_ma_{name}'] = df_features[col].rolling(
                window=window, min_periods=1
            ).mean()
            
            # Écart-type mobile
            df_features[f'{col}_std_{name}'] = df_features[col].rolling(
                window=window, min_periods=1
            ).std().fillna(0)
            
            # Range (max - min) - plus informatif que min/max séparés
            df_features[f'{col}_range_{name}'] = (
                df_features[col].rolling(window=window, min_periods=1).max() -
                df_features[col].rolling(window=window, min_periods=1).min()
            )
            
            print(f"    -> ma_{name}, std_{name}, range_{name}")
    
    # Différences (taux de variation) + dérivée seconde
    for col in numeric_cols[:5]:
        # Première dérivée (changement instantané)
        df_features[f'{col}_diff'] = df_features[col].diff().fillna(0)
        
        # Deuxième dérivée (accélération du changement)
        df_features[f'{col}_diff2'] = df_features[f'{col}_diff'].diff().fillna(0)
        
        # Changement sur 10 secondes
        df_features[f'{col}_diff_10'] = df_features[col].diff(10).fillna(0)
        # pct_change can produce inf when dividing by zero - replace inf with 0
        df_features[f'{col}_pct_change'] = df_features[col].pct_change().replace([np.inf, -np.inf], 0).fillna(0)

    # Lag features (mémoire temporelle)
    for col in numeric_cols[:5]:
        df_features[f'{col}_lag_1'] = df_features[col].shift(1).bfill()
        df_features[f'{col}_lag_10'] = df_features[col].shift(10).bfill()
        df_features[f'{col}_lag_60'] = df_features[col].shift(60).bfill()
    
    # Features cycliques (heure, jour)
    df_features['hour'] = df_features.index.hour
    df_features['hour_sin'] = np.sin(2 * np.pi * df_features['hour'] / 24)
    df_features['hour_cos'] = np.cos(2 * np.pi * df_features['hour'] / 24)
    df_features['dayofweek'] = df_features.index.dayofweek
    df_features['dayofweek_sin'] = np.sin(2 * np.pi * df_features['dayofweek'] / 7)
    df_features['dayofweek_cos'] = np.cos(2 * np.pi * df_features['dayofweek'] / 7)
    
    # Indicateur weekend
    df_features['is_weekend'] = (df_features['dayofweek'] >= 5).astype(int)
    
    print(f"\n[OK] Nouvelles features creees: {df_features.shape[1] - df.shape[1]}")
    print(f"[OK] Dimensions finales: {df_features.shape}")
    
    return df_features


if __name__ == "__main__":
    from data_loading import load_data
    df = load_data('../MetroPT3(AirCompressor)(in).csv')
    df_features = create_temporal_features(df)
    print(df_features.head())
