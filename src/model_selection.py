# STEP 9: MODEL SELECTION
"""
Sélection du meilleur modèle avec F2-score (privilégie recall).
En maintenance prédictive, il vaut mieux un faux positif qu'une panne manquée.
"""


def select_best_model(results, metric='f2', constraints=None, verbose=True):
    """
    Sélectionne le meilleur modèle avec contraintes optionnelles.

    Args:
        results: Dict des résultats
        metric: Métrique de sélection ('f2', 'f1', 'pr_auc')
        constraints: Dict optionnel de contraintes de déploiement
                    Exemple: {'max_latency_ms': 100, 'max_size_mb': 50}
        verbose: Si True, affiche les détails

    Returns:
        Nom du meilleur modèle
    """
    print("\n" + "="*60)
    print("STEP 9: MODEL SELECTION")
    print("="*60)

    # Utiliser F2 par défaut, sinon F1
    if metric not in results[list(results.keys())[0]]:
        metric = 'f1'
        print(f"[WARN] Métrique '{metric}' non disponible, utilisation de 'f1'")

    # Appliquer les contraintes de déploiement
    eligible_models = list(results.keys())

    if constraints:
        print(f"\n[CONSTRAINTS] Contraintes de déploiement:")

        if 'max_size_mb' in constraints:
            print(f"  - Taille max: {constraints['max_size_mb']} MB")
            # Filtrer les modèles trop gros
            # (nécessiterait d'avoir les tailles dans results)

        if 'max_latency_ms' in constraints:
            print(f"  - Latence max: {constraints['max_latency_ms']} ms")
            # Filtrer les modèles trop lents

        if 'min_recall' in constraints:
            min_recall = constraints['min_recall']
            print(f"  - Recall minimum: {min_recall}")
            eligible_models = [
                name for name in eligible_models
                if results[name].get('recall', 0) >= min_recall
            ]
            if len(eligible_models) < len(results):
                excluded = set(results.keys()) - set(eligible_models)
                print(f"    → Modèles exclus (recall < {min_recall}): {excluded}")

        if 'max_fpr' in constraints:
            max_fpr = constraints['max_fpr']
            print(f"  - Taux de faux positifs max: {max_fpr}")
            # Filtrer selon le taux de faux positifs

    if not eligible_models:
        print(f"\n[ERROR] Aucun modèle ne satisfait les contraintes!")
        print(f"        Relaxer les contraintes ou ajuster les hyperparamètres.")
        return None

    # Sélectionner parmi les modèles éligibles
    eligible_results = {k: v for k, v in results.items() if k in eligible_models}
    best_model = max(eligible_results.keys(), key=lambda k: eligible_results[k][metric])

    print(f"\n[OK] Critère de sélection: {metric.upper()}")
    if metric == 'f2':
        print("  → F2-score: Privilégie le recall (détecter les pannes)")
    elif metric == 'f1':
        print("  → F1-score: Équilibre precision et recall")
    elif metric == 'pr_auc':
        print("  → PR-AUC: Performance globale sur données déséquilibrées")

    print(f"\n[OK] Meilleur modèle: {best_model}")
    print(f"  {metric.upper()}: {results[best_model][metric]:.4f}")

    # Afficher toutes les métriques du meilleur modèle
    if verbose:
        print(f"\n  Toutes les métriques:")
        for metric_name, value in results[best_model].items():
            if isinstance(value, float):
                print(f"    {metric_name:15s}: {value:.4f}")

    # Comparaison avec le second meilleur
    if len(eligible_results) > 1:
        sorted_models = sorted(eligible_results.keys(),
                              key=lambda k: eligible_results[k][metric],
                              reverse=True)
        second_best = sorted_models[1]
        best_score = results[best_model][metric]
        second_score = results[second_best][metric]
        diff = best_score - second_score

        print(f"\n[COMPARISON] vs second meilleur ({second_best}):")
        print(f"  Écart {metric.upper()}: {diff:+.4f} ({100*diff/second_score:+.1f}%)")

        if diff < 0.01:
            print(f"  [INFO] Écart faible! Considérer:")
            print(f"    - Complexité du modèle (plus simple = mieux)")
            print(f"    - Temps d'entraînement/inférence")
            print(f"    - Interprétabilité")

    # Recommandations pour l'amélioration
    print(f"\n[NEXT STEPS] Pistes d'amélioration:")

    best_recall = results[best_model].get('recall', 0)
    best_precision = results[best_model].get('precision', 0)

    if best_recall < 0.80:
        print(f"  1. Recall relativement faible ({best_recall:.3f})")
        print(f"     → Ajuster le seuil de décision (threshold tuning)")
        print(f"     → Augmenter le poids de la classe minoritaire")
        print(f"     → Ajouter plus de features temporelles")

    if best_precision < 0.50:
        print(f"  2. Precision faible ({best_precision:.3f})")
        print(f"     → Beaucoup de fausses alarmes")
        print(f"     → Affiner les features (éliminer le bruit)")
        print(f"     → Envisager des modèles plus complexes")

    if results[best_model].get('pr_auc', 0) < 0.70:
        print(f"  3. PR-AUC sous 0.70")
        print(f"     → Performance globale à améliorer")
        print(f"     → Collecter plus de données d'anomalies")
        print(f"     → Essayer des architectures différentes (LSTM, etc.)")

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
