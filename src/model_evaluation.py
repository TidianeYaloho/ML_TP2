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
    confusion_matrix, classification_report, precision_recall_curve
)
import matplotlib.pyplot as plt
import os


def plot_precision_recall_curve(y_true, y_proba, model_name, save_path='figures/'):
    """
    Trace la courbe Precision-Recall.
    IMPORTANT: Meilleure que ROC pour données déséquilibrées.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)

    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, 'b-', linewidth=2)
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title(f'Precision-Recall Curve - {model_name}', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)

    # Ajouter le score PR-AUC
    pr_auc = average_precision_score(y_true, y_proba)
    plt.text(0.05, 0.95, f'PR-AUC = {pr_auc:.3f}',
             transform=plt.gca().transAxes, fontsize=12,
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    os.makedirs(save_path, exist_ok=True)
    plt.savefig(os.path.join(save_path, f'pr_curve_{model_name}.png'),
                dpi=150, bbox_inches='tight')
    plt.close()


def find_optimal_threshold(model, X_val, y_val, metric='f2', plot=False):
    """
    Trouve le seuil optimal pour la classification binaire.
    Inclut une option de visualisation.
    """
    # Obtenir les probabilités
    y_proba = model.predict_proba(X_val)[:, 1]

    # Tester différents seuils
    thresholds = np.arange(0.01, 0.99, 0.01)
    best_threshold = 0.5
    best_score = 0

    # Stocker tous les scores pour visualisation
    scores = []

    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)

        if metric == 'f2':
            score = fbeta_score(y_val, y_pred, beta=2, zero_division=0)
        elif metric == 'f1':
            score = f1_score(y_val, y_pred, zero_division=0)
        elif metric == 'recall':
            score = recall_score(y_val, y_pred, zero_division=0)
        elif metric == 'precision':
            score = precision_score(y_val, y_pred, zero_division=0)
        else:
            score = fbeta_score(y_val, y_pred, beta=2, zero_division=0)

        scores.append(score)

        if score > best_score:
            best_score = score
            best_threshold = threshold

    # Visualisation optionnelle
    if plot:
        plt.figure(figsize=(10, 6))
        plt.plot(thresholds, scores, 'b-', linewidth=2)
        plt.axvline(best_threshold, color='r', linestyle='--',
                   label=f'Optimal threshold = {best_threshold:.2f}')
        plt.axhline(best_score, color='g', linestyle='--', alpha=0.3,
                   label=f'Best {metric} = {best_score:.3f}')
        plt.xlabel('Threshold', fontsize=12)
        plt.ylabel(f'{metric.upper()} Score', fontsize=12)
        plt.title(f'Threshold Optimization - {metric.upper()}', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'figures/threshold_optimization_{metric}.png', dpi=150, bbox_inches='tight')
        plt.close()

    return best_threshold, best_score


def evaluate_models_with_threshold(models, X_val, y_val, metric='f2', plot_optimization=True):
    """
    Évalue les modèles avec seuil optimal.
    Inclut une comparaison avant/après optimisation du seuil.
    """
    print("\n" + "="*60)
    print("STEP 7b: THRESHOLD TUNING (Optimisation du seuil)")
    print("="*60)

    results = {}
    optimal_thresholds = {}

    for name, model in models.items():
        print(f"\n{'='*60}")
        print(f"{name}")
        print(f"{'='*60}")

        # Évaluation AVANT threshold tuning
        y_pred_default = model.predict(X_val)
        f2_default = fbeta_score(y_val, y_pred_default, beta=2, zero_division=0)
        recall_default = recall_score(y_val, y_pred_default, zero_division=0)

        print(f"\nAvant threshold tuning (seuil=0.5):")
        print(f"  F2:     {f2_default:.4f}")
        print(f"  Recall: {recall_default:.4f}")

        # Trouver le seuil optimal
        best_threshold, best_score = find_optimal_threshold(
            model, X_val, y_val, metric, plot=plot_optimization
        )
        optimal_thresholds[name] = best_threshold

        print(f"\nAprès threshold tuning:")
        print(f"  Seuil optimal: {best_threshold:.2f}")
        print(f"  {metric.upper()}: {best_score:.4f} (+{best_score - f2_default:+.4f})")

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

        # Comparaison détaillée
        print(f"\nComparaison seuil 0.5 vs optimal ({best_threshold:.2f}):")
        print(f"  Recall: {recall_default:.4f} → {metrics['recall']:.4f} ({metrics['recall'] - recall_default:+.4f})")
        print(f"  F2:     {f2_default:.4f} → {metrics['f2']:.4f} ({metrics['f2'] - f2_default:+.4f})")

        # Recommandation
        if best_threshold < 0.3:
            print(f"\n  [INFO] Seuil très bas ({best_threshold:.2f})")
            print(f"         → Modèle favorise fortement le recall (peu de pannes manquées)")
            print(f"         → Attendez-vous à plus de fausses alarmes")
        elif best_threshold > 0.7:
            print(f"\n  [WARN] Seuil élevé ({best_threshold:.2f})")
            print(f"         → Modèle favorise la précision (peu de fausses alarmes)")
            print(f"         → Risque de manquer des pannes réelles")

    return results, optimal_thresholds


def evaluate_models(models, X_val, y_val, detailed=True, save_plots=True):
    """
    Évalue les modèles avec métriques adaptées au déséquilibre.
    Génère un rapport détaillé avec visualisations.
    """
    print("\n" + "="*60)
    print("STEP 7: MODEL EVALUATION (Métriques déséquilibre)")
    print("="*60)

    results = {}

    for name, model in models.items():
        print(f"\n{'='*60}")
        print(f"{name}")
        print(f"{'='*60}")

        y_pred = model.predict(X_val)

        # Métriques de base
        metrics = {
            'accuracy': accuracy_score(y_val, y_pred),
            'precision': precision_score(y_val, y_pred, zero_division=0),
            'recall': recall_score(y_val, y_pred, zero_division=0),
            'f1': f1_score(y_val, y_pred, zero_division=0),
            'f2': fbeta_score(y_val, y_pred, beta=2, zero_division=0),
        }

        # Métriques probabilistes
        if len(np.unique(y_val)) == 2:
            if hasattr(model, 'predict_proba'):
                y_proba = model.predict_proba(X_val)[:, 1]
                metrics['roc_auc'] = roc_auc_score(y_val, y_proba)
                metrics['pr_auc'] = average_precision_score(y_val, y_proba)

                # Sauvegarder les courbes PR
                if save_plots:
                    plot_precision_recall_curve(y_val, y_proba, name)

        results[name] = metrics

        # Affichage standard
        print(f"\nMétriques de performance:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f} {'[*]' if metrics['recall'] > 0.8 else ''}")
        print(f"  F1:        {metrics['f1']:.4f}")
        print(f"  F2:        {metrics['f2']:.4f} [*]")
        if 'roc_auc' in metrics:
            print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
        if 'pr_auc' in metrics:
            print(f"  PR-AUC:    {metrics['pr_auc']:.4f} [*]")

        # Matrice de confusion
        if detailed:
            cm = confusion_matrix(y_val, y_pred)
            print(f"\nMatrice de confusion:")
            print(f"                 Prédit")
            print(f"                 Normal  Panne")
            print(f"  Réel Normal    {cm[0,0]:6d}  {cm[0,1]:5d}")
            print(f"       Panne     {cm[1,0]:6d}  {cm[1,1]:5d}")

            # Interprétation métier
            tn, fp, fn, tp = cm.ravel()
            print(f"\n  Interprétation:")
            print(f"    Vrais Négatifs (TN):  {tn} - Systèmes normaux correctement identifiés")
            print(f"    Faux Positifs (FP):   {fp} - Alarmes fausses (coût maintenance inutile)")
            print(f"    Faux Négatifs (FN):   {fn} - Pannes manquées [CRITIQUE]")
            print(f"    Vrais Positifs (TP):  {tp} - Pannes correctement détectées")

            # Coût métier estimé
            # Hypothèse: FN coûte 10x plus cher que FP
            cost_fp = 1  # Coût d'une fausse alarme
            cost_fn = 10  # Coût d'une panne manquée
            total_cost = fp * cost_fp + fn * cost_fn
            print(f"\n  Coût métier estimé (FP=1, FN=10): {total_cost}")

        # Classification report détaillé
        if detailed:
            print(f"\nRapport de classification détaillé:")
            print(classification_report(y_val, y_pred,
                                       target_names=['Normal', 'Panne'],
                                       digits=4))

    # Explication
    print("\n" + "-"*60)
    print("[INFO] INTERPRÉTATION DES MÉTRIQUES:")
    print("-"*60)
    print("- F2-score: Privilégie le recall (ne pas manquer de pannes)")
    print("- PR-AUC:   Meilleur que ROC-AUC pour données déséquilibrées")
    print("- Recall:   % de pannes détectées (critique en maintenance)")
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
