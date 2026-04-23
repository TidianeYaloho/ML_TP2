"""
plot_results.py
===============
Module pour générer des visualisations complètes des résultats du pipeline ML.
Appelé à la fin de main.py pour générer les figures.
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Pas de GUI
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import (
    confusion_matrix, precision_recall_curve, 
    average_precision_score, fbeta_score
)

# Configuration du style
plt.style.use('seaborn-v0_8-whitegrid')
COLORS = ['#2196F3', '#4CAF50', '#FF9800', '#E91E63']
MODEL_NAMES_DISPLAY = {
    'LogisticRegression': 'Logistic Reg.',
    'RandomForest': 'Random Forest',
    'GradientBoosting': 'Gradient Boost.',
    'MLP': 'MLP (Neural Net)',
}


def plot_all_figures(models, compressed_models, X_test, y_test, features, figures_dir='figures'):
    """
    Génère toutes les figures d'évaluation des modèles.
    
    Args:
        models (dict): Modèles entraînés (originaux)
        compressed_models (dict): Modèles compressés (prunés)
        X_test (array): Features de test (scalées)
        y_test (array): Labels de test
        features (list): Noms des features
        figures_dir (str): Dossier où sauvegarder les figures
    """
    os.makedirs(figures_dir, exist_ok=True)
    print("\n" + "="*60)
    print("STEP 12: GÉNÉRATION DES FIGURES D'ÉVALUATION")
    print("="*60)
    
    try:
        fig_confusion_matrices(models, X_test, y_test, figures_dir)
        fig_pr_curves(models, X_test, y_test, figures_dir)
        fig_feature_importance(models, features, figures_dir)
        fig_model_comparison(models, X_test, y_test, figures_dir)
        fig_compression_impact(models, compressed_models, X_test, y_test, figures_dir)
        print("\n[OK] Toutes les figures ont été générées avec succès dans 'figures/'.")
    except Exception as e:
        print(f"\n[ERREUR] Impossible de générer certaines figures : {e}")


def fig_confusion_matrices(models, X_test, y_test, figures_dir):
    """Matrice de confusion pour chaque modèle."""
    print("  🎨 Figure: Matrices de confusion...")
    n = len(models)
    if n == 0: return
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5))
    if n == 1: axes = [axes]
    
    for idx, (name, model) in enumerate(models.items()):
        if hasattr(model, 'predict_proba'):
            y_proba = model.predict_proba(X_test)[:, 1]
            y_pred = (y_proba >= 0.01).astype(int) # Seuil optimisé par défaut
        else:
            y_pred = model.predict(X_test)
            
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                    xticklabels=['Normal', 'Panne'],
                    yticklabels=['Normal', 'Panne'])
        axes[idx].set_title(MODEL_NAMES_DISPLAY.get(name, name), fontweight='bold')
        axes[idx].set_ylabel('Réel')
        axes[idx].set_xlabel('Prédit')
        
    plt.suptitle('Matrices de Confusion — Test Set', fontsize=14, fontweight='bold', y=1.05)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'confusion_matrices.png'), dpi=150, bbox_inches='tight')
    plt.close()


def fig_pr_curves(models, X_test, y_test, figures_dir):
    """Courbes Precision-Recall pour les modèles probabilistes."""
    print("  🎨 Figure: Courbes Precision-Recall...")
    fig, ax = plt.subplots(figsize=(8, 6))
    
    for idx, (name, model) in enumerate(models.items()):
        if not hasattr(model, 'predict_proba'): continue
        y_proba = model.predict_proba(X_test)[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, y_proba)
        ap = average_precision_score(y_test, y_proba)
        
        ax.plot(recall, precision, color=COLORS[idx % len(COLORS)], linewidth=2,
                label=f'{MODEL_NAMES_DISPLAY.get(name, name)} (PR-AUC={ap:.3f})')
                
    baseline = y_test.mean()
    ax.axhline(y=baseline, color='gray', linestyle='--', alpha=0.5, label=f'Baseline ({baseline:.3f})')
    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title('Courbes Precision-Recall — Test Set', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'pr_curves.png'), dpi=150, bbox_inches='tight')
    plt.close()


def fig_feature_importance(models, features, figures_dir):
    """Top 15 des features pour le modèle d'ensemble (Random Forest)."""
    print("  🎨 Figure: Feature Importance...")
    rf = models.get('RandomForest')
    if rf is None or not hasattr(rf, 'feature_importances_'):
        return
        
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1][:15]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    feature_names = [features[i] for i in indices]
    values = importances[indices]
    
    bars = ax.barh(range(len(indices)), values[::-1], color='#2196F3')
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels(feature_names[::-1], fontsize=10)
    ax.set_xlabel('Importance', fontsize=12)
    ax.set_title('Top 15 Features — Random Forest', fontsize=14, fontweight='bold')
    ax.grid(True, axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'feature_importance.png'), dpi=150, bbox_inches='tight')
    plt.close()


def fig_model_comparison(models, X_test, y_test, figures_dir):
    """Comparaison de tous les modèles avec bar chart."""
    print("  🎨 Figure: Comparaison des Modèles...")
    from sklearn.metrics import precision_score, recall_score
    
    data = {}
    for name, model in models.items():
        if hasattr(model, 'predict_proba'):
            y_proba = model.predict_proba(X_test)[:, 1]
            y_pred = (y_proba >= 0.01).astype(int)
            pr_auc = average_precision_score(y_test, y_proba)
        else:
            y_pred = model.predict(X_test)
            pr_auc = 0
            
        data[MODEL_NAMES_DISPLAY.get(name, name)] = {
            'Precision': precision_score(y_test, y_pred, zero_division=0),
            'Recall': recall_score(y_test, y_pred, zero_division=0),
            'F2': fbeta_score(y_test, y_pred, beta=2, zero_division=0),
            'PR-AUC': pr_auc,
        }
        
    model_names = list(data.keys())
    metrics_names = ['Precision', 'Recall', 'F2', 'PR-AUC']
    x = np.arange(len(model_names))
    width = 0.18
    
    fig, ax = plt.subplots(figsize=(12, 6))
    for i, metric in enumerate(metrics_names):
        values = [data[m][metric] for m in model_names]
        ax.bar(x + i * width, values, width, label=metric, color=COLORS[i])
        
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(model_names, fontsize=11)
    ax.set_title('Comparaison des Modèles — Test Set', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, axis='y', alpha=0.3)
    ax.set_ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'model_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()


def fig_compression_impact(models, compressed_models, X_test, y_test, figures_dir):
    """Impact du pruning (compression) sur le RF."""
    print("  🎨 Figure: Impact de la Compression...")
    rf_orig = models.get('RandomForest')
    rf_pruned = compressed_models.get('RF_Pruned') or compressed_models.get('RandomForest_pruned')
    
    if rf_orig is None or rf_pruned is None: return
    
    versions = {}
    from sklearn.metrics import precision_score, recall_score
    for label, model in [('Original', rf_orig), ('Pruned', rf_pruned)]:
        y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else model.predict(X_test)
        y_pred = (y_proba >= 0.01).astype(int) if hasattr(model, 'predict_proba') else y_proba
        
        versions[label] = {
            'F2': fbeta_score(y_test, y_pred, beta=2, zero_division=0),
            'Recall': recall_score(y_test, y_pred, zero_division=0),
            'Precision': precision_score(y_test, y_pred, zero_division=0),
        }
        
    fig, ax = plt.subplots(figsize=(7, 5))
    metrics = ['F2', 'Recall', 'Precision']
    x = np.arange(len(metrics))
    width = 0.35
    
    ax.bar(x - width/2, [versions['Original'][m] for m in metrics], width, label='Original', color='#2196F3')
    ax.bar(x + width/2, [versions['Pruned'][m] for m in metrics], width, label='Pruned', color='#FF9800')
    
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=11)
    ax.set_title('Random Forest : Impact du Pruning (Performance)', fontweight='bold')
    ax.legend()
    ax.grid(True, axis='y', alpha=0.3)
    ax.set_ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'compression_impact.png'), dpi=150, bbox_inches='tight')
    plt.close()
