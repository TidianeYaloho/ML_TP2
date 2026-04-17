# STEP 7: MODEL EVALUATION
"""
Évaluation avec métriques adaptées au déséquilibre:
- PR-AUC (Precision-Recall AUC) meilleur que ROC-AUC pour données déséquilibrées
- F2-score privilégie le recall (ne pas manquer de pannes)
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, fbeta_score,
    confusion_matrix
)


def find_optimal_threshold(model, X_val, y_val, metric='f2'):
    """
    Trouve le seuil optimal pour la classification binaire.
    
    Args:
        model: Modèle entraîné
        X_val: Features validation
        y_val: Target validation
        metric: Métrique à optimiser ('f2', 'f1', 'recall', 'pr_auc')
        
    Returns:
        Seuil optimal
    """
    # Obtenir les probabilités
    y_proba = model.predict_proba(X_val)[:, 1]
    
    # Tester différents seuils
    thresholds = np.arange(0.01, 0.99, 0.01)
    best_threshold = 0.5
    best_score = 0
    
    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)
        
        if metric == 'f2':
            score = fbeta_score(y_val, y_pred, beta=2, zero_division=0)
        elif metric == 'f1':
            score = f1_score(y_val, y_pred, zero_division=0)
        elif metric == 'recall':
            score = recall_score(y_val, y_pred, zero_division=0)
        elif metric == 'pr_auc':
            score = average_precision_score(y_val, y_proba)
        else:
            score = fbeta_score(y_val, y_pred, beta=2, zero_division=0)
        
        if score > best_score:
            best_score = score
            best_threshold = threshold
    
    return best_threshold, best_score


def evaluate_models_with_threshold(models, X_val, y_val, metric='f2'):
    """
    Évalue les modèles avec seuil optimal pour optimiser la détection.
    
    Args:
        models: Dict des modèles
        X_val: Features validation
        y_val: Target validation
        metric: Métrique pour trouver le seuil optimal
        
    Returns:
        Dict des résultats avec seuils optimaux
    """
    print("\n" + "="*60)
    print("STEP 7b: THRESHOLD TUNING (Optimisation du seuil)")
    print("="*60)
    
    results = {}
    optimal_thresholds = {}
    
    for name, model in models.items():
        print(f"\n--- {name} ---")
        
        # Trouver le seuil optimal
        best_threshold, best_score = find_optimal_threshold(model, X_val, y_val, metric)
        optimal_thresholds[name] = best_threshold
        
        print(f"  Seuil optimal: {best_threshold:.2f}")
        print(f"  {metric.upper()} avec seuil optimal: {best_score:.4f}")
        
        # Appliquer le seuil optimal
        y_proba = model.predict_proba(X_val)[:, 1]
        y_pred_optimal = (y_proba >= best_threshold).astype(int)
        
        # Métriques avec seuil optimal
        metrics = {
            'accuracy': accuracy_score(y_val, y_pred_optimal),
            'precision': precision_score(y_val, y_pred_optimal, zero_division=0),
            'recall': recall_score(y_val, y_pred_optimal, zero_division=0),
            'f1': f1_score(y_val, y_pred_optimal, zero_division=0),
            'f2': fbeta_score(y_val, y_pred_optimal, beta=2, zero_division=0),
            'roc_auc': roc_auc_score(y_val, y_proba),
            'pr_auc': average_precision_score(y_val, y_proba),
            'optimal_threshold': best_threshold,
        }
        
        results[name] = metrics
        
        # Affichage
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f} [*]")
        print(f"  F1:        {metrics['f1']:.4f}")
        print(f"  F2:        {metrics['f2']:.4f} [*]")
        print(f"  PR-AUC:    {metrics['pr_auc']:.4f}")
    
    return results, optimal_thresholds


def evaluate_models(models, X_val, y_val):
    """
    Évalue les modèles avec métriques adaptées au déséquilibre.
    
    Args:
        models: Dict des modèles
        X_val: Features validation
        y_val: Target validation
        
    Returns:
        Dict des résultats
    """
    print("\n" + "="*60)
    print("STEP 7: MODEL EVALUATION (Métriques déséquilibre)")
    print("="*60)
    
    results = {}
    
    for name, model in models.items():
        y_pred = model.predict(X_val)
        
        # Métriques de base
        metrics = {
            'accuracy': accuracy_score(y_val, y_pred),
            'precision': precision_score(y_val, y_pred, zero_division=0),
            'recall': recall_score(y_val, y_pred, zero_division=0),
            'f1': f1_score(y_val, y_pred, zero_division=0),
            'f2': fbeta_score(y_val, y_pred, beta=2, zero_division=0),  # Privilégie recall
        }
        
        # Métriques probabilistes (si classification binaire)
        if len(np.unique(y_val)) == 2:
            if hasattr(model, 'predict_proba'):
                y_proba = model.predict_proba(X_val)[:, 1]
                metrics['roc_auc'] = roc_auc_score(y_val, y_proba)
                # PR-AUC est meilleur que ROC-AUC pour données déséquilibrées
                metrics['pr_auc'] = average_precision_score(y_val, y_proba)
        
        results[name] = metrics
        
        # Affichage
        print(f"\n{name}:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1:        {metrics['f1']:.4f}")
        print(f"  F2:        {metrics['f2']:.4f}")  # F2 privilégie le recall
        if 'roc_auc' in metrics:
            print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
        if 'pr_auc' in metrics:
            print(f"  PR-AUC:    {metrics['pr_auc']:.4f} [*]")  # Metrique cle pour desequilibre

    # Explication
    print("\n" + "-"*60)
    print("[INFO] INTERPRETATION DES METRIQUES:")
    print("-"*60)
    print("- F2-score: Privilegie le recall (ne pas manquer de pannes)")
    print("- PR-AUC:   Meilleur que ROC-AUC pour donnees desequilibrees")
    print("- Recall:   % de pannes detectees (critique en maintenance)")
    print("-"*60)
    
    return results


def print_feature_importance(models, features):
    """
    Affiche l'importance des features pour les modèles qui le permettent.
    
    Args:
        models: Dict des modèles
        features: Liste des noms de features
    """
    print("\n" + "="*60)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("="*60)
    
    for name, model in models.items():
        if hasattr(model, 'feature_importances_'):
            # Pour Random Forest et Gradient Boosting
            importances = model.feature_importances_
            indices = np.argsort(importances)[::-1]
            
            print(f"\n{name}:")
            print("-"*40)
            print("Top 10 features:")
            for i in range(min(10, len(features))):
                idx = indices[i]
                print(f"  {i+1}. {features[idx]}: {importances[idx]:.4f}")
                
        elif hasattr(model, 'coef_'):
            # Pour Logistic Regression
            importances = np.abs(model.coef_[0])
            indices = np.argsort(importances)[::-1]
            
            print(f"\n{name}:")
            print("-"*40)
            print("Top 10 features (by absolute coefficient):")
            for i in range(min(10, len(features))):
                idx = indices[i]
                print(f"  {i+1}. {features[idx]}: {importances[idx]:.4f}")


if __name__ == "__main__":
    from data_loading import load_data
    from data_split import split_data
    from feature_scaling import scale_features
    from model_training import train_models
    
    df = load_data('../MetroPT3(AirCompressor)(in).csv')
    X_train, X_val, X_test, y_train, y_val, y_test, features = split_data(df, 'label')
    X_train_s, X_val_s, X_test_s, scaler = scale_features(X_train, X_val, X_test)
    models = train_models(X_train_s, y_train)
    results = evaluate_models(models, X_val_s, y_val)
