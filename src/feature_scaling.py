# STEP 5: FEATURE SCALING
"""
Mise à l'échelle des features.
"""

from sklearn.preprocessing import StandardScaler


def scale_features(X_train, X_val, X_test, method='standard'):
    """
    Mise à l'échelle.
    
    Args:
        X_train: Données train
        X_val: Données validation
        X_test: Données test
        method: 'standard' ou 'minmax'
        
    Returns:
        X_train_scaled, X_val_scaled, X_test_scaled, scaler
    """
    print("\n" + "="*60)
    print("STEP 5: FEATURE SCALING")
    print("="*60)
    
    if method == 'standard':
        scaler = StandardScaler()
    else:
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
    
    # Fit sur train uniquement
    scaler.fit(X_train)
    
    # Transform sur tous
    X_train_scaled = scaler.transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"[OK] Scaler: {method}")
    print(f"[OK] Shape: {X_train_scaled.shape}")
    
    return X_train_scaled, X_val_scaled, X_test_scaled, scaler


if __name__ == "__main__":
    from data_loading import load_data
    from data_split import split_data
    
    df = load_data('../MetroPT3(AirCompressor)(in).csv')
    X_train, X_val, X_test, y_train, y_val, y_test, features = split_data(df, 'target')
    X_train_s, X_val_s, X_test_s, scaler = scale_features(X_train, X_val, X_test)
