# STEP 8: MODEL COMPARISON
"""
Comparaison des modèles avec F2-score (privilégie recall).
"""

import pandas as pd


def compare_models(results):
    """
    Compare les modèles avec F2-score comme métrique principale.
    
    Args:
        results: Dict des résultats
        
    Returns:
        DataFrame comparatif
    """
    print("\n" + "="*60)
    print("STEP 8: MODEL COMPARISON (F2-score prioritaire)")
    print("="*60)
    
    # Tableau comparatif
    df = pd.DataFrame(results).T
    
    # Trier par F2 (privilégie recall - ne pas manquer de pannes)
    if 'f2' in df.columns:
        df = df.sort_values('f2', ascending=False)
        primary_metric = 'F2'
    else:
        df = df.sort_values('f1', ascending=False)
        primary_metric = 'F1'
    
    print(f"\n--- Tableau Comparatif (trié par {primary_metric}) ---")
    print(df.to_string())
    
    print(f"\n[OK] {primary_metric} privilegie le recall:")
    print("  -> Mieux vaut un faux positif qu'un faux negatif (panne manquee)")
    
    return df


if __name__ == "__main__":
    from data_loading import load_data
    from data_split import split_data
    from feature_scaling import scale_features
    from model_training import train_models
    from model_evaluation import evaluate_models
    
    df = load_data('../MetroPT3(AirCompressor)(in).csv')
    X_train, X_val, X_test, y_train, y_val, y_test, features = split_data(df, 'label')
    X_train_s, X_val_s, X_test_s, scaler = scale_features(X_train, X_val, X_test)
    models = train_models(X_train_s, y_train, use_smote=True)
    results = evaluate_models(models, X_val_s, y_val)
    df = compare_models(results)
