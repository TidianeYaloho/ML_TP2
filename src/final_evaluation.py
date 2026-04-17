# STEP 11: FINAL EVALUATION
"""
Évaluation finale sur test set + métriques de déploiement.
Mesure latence d'inférence et taille mémoire (critique pour I4.0).
"""

import numpy as np
import time
from sklearn.metrics import (
    accuracy_score, f1_score, fbeta_score, confusion_matrix,
    average_precision_score, precision_score, recall_score
)


def measure_inference_time(model, X_test, n_runs=100):
    """
    Mesure le temps d'inférence moyen.
    Critique pour le déploiement en temps réel sur systèmes embarqués.
    
    Args:
        model: Modèle entraîné
        X_test: Features test
        n_runs: Nombre de runs pour moyenne
        
    Returns:
        Latence moyenne en millisecondes
    """
    # Warm-up
    _ = model.predict(X_test[:10])
    
    # Mesure
    start = time.time()
    for _ in range(n_runs):
        _ = model.predict(X_test[:100])  # Batch de 100 échantillons
    end = time.time()
    
    avg_latency_ms = ((end - start) / n_runs) * 1000
    return avg_latency_ms


def final_evaluation(models, compressed, X_test, y_test, best_model_name, compression_info=None, optimal_thresholds=None):
    """
    Évaluation finale + métriques de déploiement.
    
    Args:
        models: Dict des modèles originaux
        compressed: Dict des modèles compressés
        X_test: Features test
        y_test: Target test
        best_model_name: Nom du meilleur modèle
        compression_info: Infos de compression (taille, etc.)
        optimal_thresholds: Dict des seuils optimaux par modèle
    """
    print("\n" + "="*60)
    print("STEP 11: FINAL EVALUATION")
    print("="*60)
    
    # Modèle original avec seuil optimal
    print(f"\n--- {best_model_name} (Original) ---")
    model = models[best_model_name]
    
    # Appliquer le seuil optimal si disponible
    if optimal_thresholds and best_model_name in optimal_thresholds:
        threshold = optimal_thresholds[best_model_name]
        print(f"[INFO] Application du seuil optimal: {threshold:.2f}")
        y_proba = model.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= threshold).astype(int)
    else:
        y_pred = model.predict(X_test)
    
    # Metriques principales
    print("\n[STATS] METRIQUES DE PERFORMANCE:")
    print(f"  Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"  Precision: {precision_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"  Recall:    {recall_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"  F1:        {f1_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"  F2:        {fbeta_score(y_test, y_pred, beta=2, zero_division=0):.4f}")
    
    if hasattr(model, 'predict_proba'):
        y_proba = model.predict_proba(X_test)[:, 1]
        print(f"  PR-AUC:    {average_precision_score(y_test, y_proba):.4f}")
    
    # Matrice de confusion
    print(f"\n[MATRIX] MATRICE DE CONFUSION:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"                 Predi")
    print(f"                 Normal  Panne")
    print(f"  Reel Normal    {cm[0,0]:6d}  {cm[0,1]:5d}")
    print(f"       Panne     {cm[1,0]:6d}  {cm[1,1]:5d}")

    # Interpretation metier
    tn, fp, fn, tp = cm.ravel()
    print(f"\n  [OK] Vrais negatifs (normal detecte):   {tn}")
    print(f"  [WARN] Faux positifs (alarme fausse):   {fp}")
    print(f"  [X] Faux negatifs (panne manquee):      {fn} [*] CRITIQUE")
    print(f"  [OK] Vrais positifs (panne detectee):   {tp}")

    # Metriques de deploiement
    print("\n[DEPLOY] METRIQUES DE DEPLOIEMENT:")
    latency_ms = measure_inference_time(model, X_test, n_runs=100)
    print(f"  Latence d'inference: {latency_ms:.2f} ms")

    if latency_ms < 10:
        print(f"  [OK] Latence acceptable pour temps reel (< 10ms)")
    elif latency_ms < 100:
        print(f"  [WARN] Latence moyenne (10-100ms)")
    else:
        print(f"  [X] Latence trop elevee (> 100ms)")

    # Taille modele
    if compression_info and best_model_name in compression_info:
        info = compression_info[best_model_name]
        print(f"\n[SIZE] TAILLE DU MODELE:")
        print(f"  Original:   {info['original_size_mb']:.2f} MB")
        print(f"  Compresse:  {info['compressed_size_mb']:.2f} MB")
        print(f"  Reduction:  {info['reduction_percent']:.1f}%")
    
    # Modèle compressé avec seuil optimal
    if compressed:
        print(f"\n--- {best_model_name} (Compressé) ---")
        
        # Trouver le modèle compressé correspondant
        for name, comp_model in compressed.items():
            if any(x in name for x in ['pruned', 'quantized']):
                # Appliquer le seuil optimal au modèle compressé aussi
                if optimal_thresholds and best_model_name in optimal_thresholds:
                    threshold = optimal_thresholds[best_model_name]
                    print(f"[INFO] Application du seuil optimal: {threshold:.2f}")
                    y_proba_c = comp_model.predict_proba(X_test)[:, 1]
                    y_pred_c = (y_proba_c >= threshold).astype(int)
                else:
                    y_pred_c = comp_model.predict(X_test)
                
                print(f"\n  Accuracy:  {accuracy_score(y_test, y_pred_c):.4f}")
                print(f"  Precision: {precision_score(y_test, y_pred_c, zero_division=0):.4f}")
                print(f"  Recall:    {recall_score(y_test, y_pred_c, zero_division=0):.4f}")
                print(f"  F1:        {f1_score(y_test, y_pred_c, zero_division=0):.4f}")
                print(f"  F2:        {fbeta_score(y_test, y_pred_c, beta=2, zero_division=0):.4f}")
                
                # Comparaison avec original
                f2_orig = fbeta_score(y_test, y_pred, beta=2, zero_division=0)
                f2_comp = fbeta_score(y_test, y_pred_c, beta=2, zero_division=0)
                
                print(f"\n  Difference F2: {f2_orig - f2_comp:+.4f}")
                
                if abs(f2_orig - f2_comp) < 0.05:
                    print("  [OK] Compression sans perte significative")
                else:
                    print("  [WARN] Perte de performance due a la compression")
                
                break
    
    print("\n" + "="*60)


if __name__ == "__main__":
    from data_loading import load_data
    from data_split import split_data
    from feature_scaling import scale_features
    from model_training import train_models
    from model_evaluation import evaluate_models
    from model_selection import select_best_model
    from model_compression import compress_models
    
    df = load_data('../MetroPT3(AirCompressor)(in).csv')
    X_train, X_val, X_test, y_train, y_val, y_test, features = split_data(df, 'label')
    X_train_s, X_val_s, X_test_s, scaler = scale_features(X_train, X_val, X_test)
    models = train_models(X_train_s, y_train, use_smote=True)
    results = evaluate_models(models, X_val_s, y_val)
    best = select_best_model(results, metric='f2')
    compressed, info = compress_models(models, X_train_s, y_train, best)
    final_evaluation(models, compressed, X_test_s, y_test, best, info)
