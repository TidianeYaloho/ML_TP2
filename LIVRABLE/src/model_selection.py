# STEP 9: MODEL SELECTION
"""
Sélection du meilleur modèle avec F2-score (privilégie recall).
En maintenance prédictive, il vaut mieux un faux positif qu'une panne manquée.
"""


def select_best_model(results, metric='f2'):
    """
    Sélectionne le meilleur modèle.
    
    Args:
        results: Dict des résultats
        metric: Métrique de sélection ('f2', 'f1', 'pr_auc')
        
    Returns:
        Nom du meilleur modèle
    """
    print("\n" + "="*60)
    print("STEP 9: MODEL SELECTION")
    print("="*60)
    
    # Utiliser F2 par défaut, sinon F1
    if metric not in results[list(results.keys())[0]]:
        metric = 'f1'
    
    best_model = max(results.keys(), key=lambda k: results[k][metric])
    
    print(f"\n[OK] Critere de selection: {metric}")
    if metric == 'f2':
        print("  -> F2-score: Privilegie le recall (detecter les pannes)")

    print(f"\n[OK] Meilleur modele: {best_model}")
    print(f"  {metric}: {results[best_model][metric]:.4f}")
    
    return best_model


if __name__ == "__main__":
    from data_loading import load_data
    from data_split import split_data
    from feature_scaling import scale_features
    from model_training import train_models
    from model_evaluation import evaluate_models
    from model_comparison import compare_models
    
    df = load_data('../MetroPT3(AirCompressor)(in).csv')
    X_train, X_val, X_test, y_train, y_val, y_test, features = split_data(df, 'label')
    X_train_s, X_val_s, X_test_s, scaler = scale_features(X_train, X_val, X_test)
    models = train_models(X_train_s, y_train, use_smote=True)
    results = evaluate_models(models, X_val_s, y_val)
    best = select_best_model(results, metric='f2')
