"""
generate_figures.py
===================
Génère TOUTES les figures pour le livrable SANS ré-entraîner les modèles.
Charge les modèles sauvegardés depuis models/*.pkl.

Usage:
    python generate_figures.py

Temps estimé: ~5-10 min (préparation données uniquement, PAS d'entraînement)
"""

import sys
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Pas de GUI, sauvegarde directe
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Ajouter src au path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from sklearn.metrics import (
    confusion_matrix, precision_recall_curve, roc_curve, 
    average_precision_score, roc_auc_score, fbeta_score
)

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'MetroPT3(AirCompressor)(in).csv')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
FIGURES_DIR = os.path.join(BASE_DIR, 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)

# Style global
plt.style.use('seaborn-v0_8-whitegrid')
COLORS = ['#2196F3', '#4CAF50', '#FF9800', '#E91E63']
MODEL_NAMES_DISPLAY = {
    'LogisticRegression': 'Logistic Reg.',
    'RandomForest': 'Random Forest',
    'GradientBoosting': 'Gradient Boost.',
    'MLP': 'MLP (Neural Net)',
}


def load_saved_models():
    """Charge les modèles déjà entraînés depuis models/*.pkl"""
    print("\n📦 Chargement des modèles sauvegardés...")
    models = {}
    model_files = {
        'LogisticRegression': 'logisticregression_original.pkl',
        'RandomForest': 'randomforest_original.pkl',
        'GradientBoosting': 'gradientboosting_original.pkl',
        'MLP': 'mlp_original.pkl',
    }
    for name, filename in model_files.items():
        path = os.path.join(MODELS_DIR, filename)
        if os.path.exists(path):
            models[name] = joblib.load(path)
            size_kb = os.path.getsize(path) / 1024
            print(f"  ✓ {name} ({size_kb:.1f} KB)")
        else:
            print(f"  ⚠ {name} introuvable: {filename}")
    
    # Charger aussi le RF pruné si disponible
    pruned_path = os.path.join(MODELS_DIR, 'rf_pruned.pkl')
    if os.path.exists(pruned_path):
        models['RF_Pruned'] = joblib.load(pruned_path)
        print(f"  ✓ RF_Pruned ({os.path.getsize(pruned_path)/1024:.1f} KB)")
    
    return models


def prepare_data():
    """Prépare les données (chargement + features + split) SANS entraîner."""
    from data_loading import load_data
    from temporal_features import create_temporal_features
    from label_creation import create_labels
    from data_preprocessing import preprocess_data
    from data_split import split_data
    
    print("\n📊 Préparation des données (pas d'entraînement)...")
    
    print("  1/5 Chargement CSV...")
    df = load_data(DATA_PATH)
    
    print("  2/5 Features temporelles...")
    df = create_temporal_features(df)
    
    print("  3/5 Création des labels...")
    df = create_labels(df)
    
    print("  4/5 Prétraitement (Winsorization)...")
    df = preprocess_data(df, target_col='label')
    
    print("  5/5 Split chronologique...")
    X_train, X_val, X_test, y_train, y_val, y_test, features = \
        split_data(df, target_col='label')
    
    # Charger le scaler sauvegardé
    scaler_path = os.path.join(MODELS_DIR, 'scaler_standard.pkl')
    if os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)
        X_val_scaled = scaler.transform(X_val)
        X_test_scaled = scaler.transform(X_test)
        print("  ✓ Scaler chargé depuis models/scaler_standard.pkl")
    else:
        from feature_scaling import scale_features
        _, X_val_scaled, X_test_scaled, scaler = scale_features(X_train, X_val, X_test)
        print("  ✓ Scaler recalculé")
    
    return df, X_val_scaled, X_test_scaled, y_val, y_test, features


# ═══════════════════════════════════════════════
# FIGURE 1: Patterns pré-panne (3 pannes)
# ═══════════════════════════════════════════════
def fig_eda_prefailure(df):
    """Génère les figures EDA pré-panne pour les 3 pannes."""
    from label_creation import FAILURE_PERIODS
    import pandas as pd
    
    print("\n🎨 Figure 1: Patterns pré-panne...")
    
    sensor = 'TP2'
    for i, (start, end) in enumerate(FAILURE_PERIODS[:3]):
        failure_date = start
        window_hours = 48
        
        t_start = pd.Timestamp(failure_date) - pd.Timedelta(hours=window_hours)
        t_end = pd.Timestamp(failure_date)
        subset = df.loc[t_start:t_end].copy()
        
        if len(subset) == 0:
            print(f"  ⚠ Pas de données pour panne {start}")
            continue
        
        fig, axes = plt.subplots(4, 1, figsize=(14, 10))
        fig.suptitle(f'{sensor} — {window_hours}h avant panne ({pd.Timestamp(failure_date).date()})',
                     fontsize=14, fontweight='bold')
        
        # Signal brut
        axes[0].plot(subset.index, subset[sensor], '#2196F3', linewidth=0.8)
        axes[0].axvline(pd.Timestamp(failure_date), color='#E91E63', linestyle='--', linewidth=2, label='Panne')
        axes[0].set_ylabel('Signal brut')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Moyennes mobiles
        for col, label, color in [
            (f'{sensor}_ma_short', '1 min', '#4CAF50'),
            (f'{sensor}_ma_medium', '5 min', '#FF9800'),
            (f'{sensor}_ma_long', '30 min', '#9C27B0')
        ]:
            if col in subset.columns:
                axes[1].plot(subset.index, subset[col], color=color, label=label, alpha=0.8)
        axes[1].axvline(pd.Timestamp(failure_date), color='#E91E63', linestyle='--', linewidth=2)
        axes[1].set_ylabel('Moyennes mobiles')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        # Écart-type
        for col, label, color in [
            (f'{sensor}_std_short', '1 min', '#4CAF50'),
            (f'{sensor}_std_medium', '5 min', '#FF9800')
        ]:
            if col in subset.columns:
                axes[2].plot(subset.index, subset[col], color=color, label=label, alpha=0.8)
        axes[2].axvline(pd.Timestamp(failure_date), color='#E91E63', linestyle='--', linewidth=2)
        axes[2].set_ylabel('Écart-type mobile')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        
        # Différence
        diff_col = f'{sensor}_diff'
        if diff_col in subset.columns:
            axes[3].plot(subset.index, subset[diff_col], '#9C27B0', alpha=0.7, linewidth=0.8)
            axes[3].axhline(0, color='k', linestyle='-', alpha=0.3)
        axes[3].axvline(pd.Timestamp(failure_date), color='#E91E63', linestyle='--', linewidth=2)
        axes[3].set_ylabel('Δ (t − t-1)')
        axes[3].set_xlabel('Temps')
        axes[3].grid(True, alpha=0.3)
        
        plt.tight_layout()
        fname = os.path.join(FIGURES_DIR, f'eda_{sensor}_{pd.Timestamp(failure_date).date()}.png')
        plt.savefig(fname, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  ✓ {fname}")


# ═══════════════════════════════════════════════
# FIGURE 2: Matrices de confusion (tous les modèles)
# ═══════════════════════════════════════════════
def fig_confusion_matrices(models, X_test, y_test):
    """Matrice de confusion pour chaque modèle sur le test set."""
    print("\n🎨 Figure 2: Matrices de confusion...")
    
    available = {k: v for k, v in models.items() if k != 'RF_Pruned'}
    n = len(available)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5))
    if n == 1:
        axes = [axes]
    
    for idx, (name, model) in enumerate(available.items()):
        # Utiliser seuil optimal (0.01 trouvé sur validation)
        if hasattr(model, 'predict_proba'):
            y_proba = model.predict_proba(X_test)[:, 1]
            y_pred = (y_proba >= 0.01).astype(int)
        else:
            y_pred = model.predict(X_test)
        
        cm = confusion_matrix(y_test, y_pred)
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                    xticklabels=['Normal', 'Panne'],
                    yticklabels=['Normal', 'Panne'])
        display_name = MODEL_NAMES_DISPLAY.get(name, name)
        axes[idx].set_title(display_name, fontweight='bold')
        axes[idx].set_ylabel('Réel')
        axes[idx].set_xlabel('Prédit')
    
    plt.suptitle('Matrices de Confusion — Test Set (seuil=0.01)', 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    fname = os.path.join(FIGURES_DIR, 'confusion_matrices.png')
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ {fname}")


# ═══════════════════════════════════════════════
# FIGURE 3: Courbes Precision-Recall
# ═══════════════════════════════════════════════
def fig_pr_curves(models, X_test, y_test):
    """Courbes PR pour tous les modèles."""
    print("\n🎨 Figure 3: Courbes Precision-Recall...")
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    for idx, (name, model) in enumerate(models.items()):
        if name == 'RF_Pruned':
            continue
        if not hasattr(model, 'predict_proba'):
            continue
        
        y_proba = model.predict_proba(X_test)[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, y_proba)
        ap = average_precision_score(y_test, y_proba)
        
        display_name = MODEL_NAMES_DISPLAY.get(name, name)
        ax.plot(recall, precision, color=COLORS[idx], linewidth=2,
                label=f'{display_name} (PR-AUC={ap:.3f})')
    
    # Baseline (proportion de la classe positive)
    baseline = y_test.mean()
    ax.axhline(y=baseline, color='gray', linestyle='--', alpha=0.5, label=f'Baseline ({baseline:.3f})')
    
    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title('Courbes Precision-Recall — Test Set', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    
    plt.tight_layout()
    fname = os.path.join(FIGURES_DIR, 'pr_curves.png')
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ {fname}")


# ═══════════════════════════════════════════════
# FIGURE 4: Feature Importance (Top 15)
# ═══════════════════════════════════════════════
def fig_feature_importance(models, features):
    """Bar chart des features les plus importantes (Random Forest)."""
    print("\n🎨 Figure 4: Feature Importance...")
    
    rf = models.get('RandomForest')
    if rf is None or not hasattr(rf, 'feature_importances_'):
        print("  ⚠ Random Forest non disponible, figure ignorée")
        return
    
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1][:15]  # Top 15
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    feature_names = [features[i] for i in indices]
    values = importances[indices]
    
    bars = ax.barh(range(len(indices)), values[::-1], color='#2196F3', edgecolor='white')
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels(feature_names[::-1], fontsize=10)
    ax.set_xlabel('Importance', fontsize=12)
    ax.set_title('Top 15 Features — Random Forest', fontsize=14, fontweight='bold')
    ax.grid(True, axis='x', alpha=0.3)
    
    # Annoter les valeurs
    for bar, val in zip(bars, values[::-1]):
        ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                f'{val:.4f}', va='center', fontsize=9, color='#333')
    
    plt.tight_layout()
    fname = os.path.join(FIGURES_DIR, 'feature_importance.png')
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ {fname}")


# ═══════════════════════════════════════════════
# FIGURE 5: Comparaison des modèles (bar chart)
# ═══════════════════════════════════════════════
def fig_model_comparison(models, X_test, y_test):
    """Bar chart comparant les métriques de tous les modèles."""
    print("\n🎨 Figure 5: Comparaison des modèles...")
    
    from sklearn.metrics import precision_score, recall_score
    
    metrics_data = {}
    for name, model in models.items():
        if name == 'RF_Pruned':
            continue
        if hasattr(model, 'predict_proba'):
            y_proba = model.predict_proba(X_test)[:, 1]
            y_pred = (y_proba >= 0.01).astype(int)
            pr_auc = average_precision_score(y_test, y_proba)
        else:
            y_pred = model.predict(X_test)
            pr_auc = 0
        
        display_name = MODEL_NAMES_DISPLAY.get(name, name)
        metrics_data[display_name] = {
            'Precision': precision_score(y_test, y_pred, zero_division=0),
            'Recall': recall_score(y_test, y_pred, zero_division=0),
            'F2': fbeta_score(y_test, y_pred, beta=2, zero_division=0),
            'PR-AUC': pr_auc,
        }
    
    model_names = list(metrics_data.keys())
    metrics_names = ['Precision', 'Recall', 'F2', 'PR-AUC']
    
    x = np.arange(len(model_names))
    width = 0.18
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for i, metric in enumerate(metrics_names):
        values = [metrics_data[m][metric] for m in model_names]
        bars = ax.bar(x + i * width, values, width, label=metric, color=COLORS[i], edgecolor='white')
        # Annoter
        for bar, val in zip(bars, values):
            if val > 0.01:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{val:.2f}', ha='center', va='bottom', fontsize=8)
    
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(model_names, fontsize=11)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Comparaison des Modèles — Test Set (seuil=0.01)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, axis='y', alpha=0.3)
    ax.set_ylim(0, 1)
    
    plt.tight_layout()
    fname = os.path.join(FIGURES_DIR, 'model_comparison.png')
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ {fname}")


# ═══════════════════════════════════════════════
# FIGURE 6: Impact de la compression
# ═══════════════════════════════════════════════
def fig_compression_impact(models, X_test, y_test):
    """Compare RF original vs RF pruné."""
    print("\n🎨 Figure 6: Impact de la compression...")
    
    rf_orig = models.get('RandomForest')
    rf_pruned = models.get('RF_Pruned')
    
    if rf_orig is None or rf_pruned is None:
        print("  ⚠ RF original ou pruné manquant, figure ignorée")
        return
    
    # Métriques
    versions = {}
    for label, model in [('Original', rf_orig), ('Pruned', rf_pruned)]:
        y_proba = model.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= 0.01).astype(int)
        
        from sklearn.metrics import precision_score, recall_score
        versions[label] = {
            'F2': fbeta_score(y_test, y_pred, beta=2, zero_division=0),
            'Recall': recall_score(y_test, y_pred, zero_division=0),
            'Precision': precision_score(y_test, y_pred, zero_division=0),
        }
    
    # Tailles des modèles
    orig_size = os.path.getsize(os.path.join(MODELS_DIR, 'randomforest_original.pkl')) / 1024
    pruned_size = os.path.getsize(os.path.join(MODELS_DIR, 'rf_pruned.pkl')) / 1024
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Subplot 1: métriques
    metrics = ['F2', 'Recall', 'Precision']
    x = np.arange(len(metrics))
    width = 0.3
    
    vals_orig = [versions['Original'][m] for m in metrics]
    vals_pruned = [versions['Pruned'][m] for m in metrics]
    
    axes[0].bar(x - width/2, vals_orig, width, label='Original', color='#2196F3', edgecolor='white')
    axes[0].bar(x + width/2, vals_pruned, width, label='Pruned', color='#FF9800', edgecolor='white')
    
    for i, (v1, v2) in enumerate(zip(vals_orig, vals_pruned)):
        axes[0].text(i - width/2, v1 + 0.01, f'{v1:.3f}', ha='center', fontsize=9)
        axes[0].text(i + width/2, v2 + 0.01, f'{v2:.3f}', ha='center', fontsize=9)
    
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrics, fontsize=11)
    axes[0].set_ylabel('Score')
    axes[0].set_title('Performance: Original vs Pruned', fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, axis='y', alpha=0.3)
    axes[0].set_ylim(0, 1)
    
    # Subplot 2: taille
    sizes = [orig_size, pruned_size]
    labels = ['Original', 'Pruned']
    bars = axes[1].bar(labels, sizes, color=['#2196F3', '#FF9800'], edgecolor='white', width=0.5)
    for bar, s in zip(bars, sizes):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                     f'{s:.0f} KB', ha='center', fontsize=11, fontweight='bold')
    reduction = (1 - pruned_size / orig_size) * 100
    axes[1].set_ylabel('Taille (KB)')
    axes[1].set_title(f'Taille du Modèle (−{reduction:.0f}%)', fontweight='bold')
    axes[1].grid(True, axis='y', alpha=0.3)
    
    plt.suptitle('Random Forest — Impact du Pruning (ccp_alpha)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    fname = os.path.join(FIGURES_DIR, 'compression_impact.png')
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ {fname}")


# ═══════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════
def main():
    print("\n" + "=" * 60)
    print("  🎨 GÉNÉRATION DES FIGURES (sans ré-entraînement)")
    print("=" * 60)
    
    # 1. Charger les modèles sauvegardés
    models = load_saved_models()
    if not models:
        print("❌ Aucun modèle trouvé dans models/. Lance d'abord main.py")
        return
    
    # 2. Préparer les données (pas d'entraînement)
    df, X_val_scaled, X_test_scaled, y_val, y_test, features = prepare_data()
    
    # 3. Générer toutes les figures
    fig_eda_prefailure(df)                              # 3 figures EDA pré-panne
    fig_confusion_matrices(models, X_test_scaled, y_test)  # Matrices de confusion
    fig_pr_curves(models, X_test_scaled, y_test)           # Courbes PR
    fig_feature_importance(models, features)                # Feature importance
    fig_model_comparison(models, X_test_scaled, y_test)     # Comparaison modèles
    fig_compression_impact(models, X_test_scaled, y_test)   # Impact compression
    
    # Résumé
    figures = [f for f in os.listdir(FIGURES_DIR) if f.endswith('.png')]
    print("\n" + "=" * 60)
    print(f"  ✅ {len(figures)} FIGURES GÉNÉRÉES dans figures/")
    print("=" * 60)
    for f in sorted(figures):
        size_kb = os.path.getsize(os.path.join(FIGURES_DIR, f)) / 1024
        print(f"  📊 {f} ({size_kb:.0f} KB)")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
