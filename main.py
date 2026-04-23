# ============================================================================
# ML TP2 - MAIN RUNNER (Version Améliorée)
# ============================================================================
"""
Pipeline ML complet pour MetroPT-3 avec améliorations critiques.

AMÉLIORATIONS vs version basique:
✓ Fenêtres temporelles métier (1min, 10min, 1h, 24h)
✓ Labels de pannes réels depuis les périodes connues
✓ Vérification anti-fuite temporelle (assertions)
✓ Visualisation patterns pré-panne
✓ Gestion déséquilibre (class_weight='balanced' ONLY - PAS de SMOTE)
✓ Métriques adaptées (F2-score, PR-AUC)
✓ Compression PyTorch (pruning + quantization int8)
✓ Métriques déploiement (latence, taille)
✓ Feature Importance analysis
"""

import sys
import os

# Ajouter src au path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_loading import load_data
from data_exploration import explore_data
from temporal_features import create_temporal_features
from label_creation import create_labels
from eda_visualization import visualize_all_failures  # NOUVEAU
from data_preprocessing import preprocess_data
from data_split import split_data
from feature_scaling import scale_features
from model_training import train_models
from model_evaluation import evaluate_models, evaluate_models_with_threshold, print_feature_importance
from model_comparison import compare_models
from model_selection import select_best_model
from model_compression import compress_models
from final_evaluation import final_evaluation
from plot_results import plot_all_figures

# Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'MetroPT3(AirCompressor)(in).csv')


def main():
    """Exécute le pipeline ML complet."""
    
    print("\n" + "#"*70)
    print("# ML TP2 - Predictive Modeling for I4.0")
    print("# MetroPT-3 Dataset - Maintenance Prédictive")
    print("# Version Améliorée avec Fenêtres Métier")
    print("#"*70)
    
    # STEP 1: Data Loading
    df = load_data(DATA_PATH)
    
    # STEP 2: Data Exploration
    explore_data(df)
    
    # STEP 2b: Temporal Features (Fenêtres métier: 1min, 10min, 1h, 24h)
    df = create_temporal_features(df)
    
    # STEP 3b: Label Creation (Pannes réelles MetroPT-3)
    df = create_labels(df)
    
    # STEP 2c: EDA Visualization (Patterns pré-panne)
    visualize_all_failures(df, sensor='TP2', n_examples=3)
    
    # STEP 3: Data Preprocessing (Winsorization)
    df = preprocess_data(df, target_col='label')
    
    # STEP 4: Data Split (Chronologique + Vérification anti-fuite)
    X_train, X_val, X_test, y_train, y_val, y_test, features = \
        split_data(df, target_col='label')
    
    # STEP 5: Feature Scaling
    X_train_scaled, X_val_scaled, X_test_scaled, scaler = \
        scale_features(X_train, X_val, X_test)
    
    # STEP 6: Model Training (class_weight only, NO SMOTE)
    models = train_models(X_train_scaled, y_train)
    
    # STEP 7: Model Evaluation (F2-score, PR-AUC) + Feature Importance
    results = evaluate_models(models, X_val_scaled, y_val)
    
    # STEP 7b: Threshold Tuning (NOUVEAU - Trouver le seuil optimal)
    results_tuned, optimal_thresholds = evaluate_models_with_threshold(
        models, X_val_scaled, y_val, metric='f2'
    )
    
    # Feature Importance Analysis
    print_feature_importance(models, features)
    
    # STEP 8: Model Comparison (avec seuils optimaux)
    comparison_df = compare_models(results_tuned)
    
    # STEP 9: Model Selection (F2 prioritaire avec seuil optimal)
    best_model_name = select_best_model(results_tuned, metric='f2')
    
    # STEP 10: Model Compression (Pruning + Quantization PyTorch)
    compressed, compression_info = compress_models(
        models, X_train_scaled, y_train, best_model_name
    )
    
    # STEP 11: Final Evaluation (Test + Latence + Taille + Seuils optimaux)
    final_evaluation(
        models, compressed, X_test_scaled, y_test, 
        best_model_name, compression_info, optimal_thresholds
    )
    
    # STEP 12: Génération de toutes les figures d'évaluation
    plot_all_figures(models, compressed, X_test_scaled, y_test, features)
    
    print("\n" + "#"*70)
    print("# ✅ PIPELINE ML TERMINÉ AVEC SUCCÈS")
    print("#"*70 + "\n")
    
    # Résumé des améliorations
    print("📋 RÉSUMÉ DES AMÉLIORATIONS:")
    print("-"*70)
    print("1. ✓ Fenêtres temporelles métier (1min, 10min, 1h, 24h)")
    print("2. ✓ Labels de pannes réels (MetroPT-3)")
    print("3. ✓ Vérification anti-fuite temporelle (assertions)")
    print("4. ✓ Visualisation patterns pré-panne (figures/)")
    print("5. ✓ Winsorization (plafonnement outliers)")
    print("6. ✓ Gestion déséquilibre (SMOTE + class_weight)")
    print("7. ✓ Métriques adaptées (F2-score, PR-AUC)")
    print("8. ✓ Compression PyTorch (pruning + quantization int8)")
    print("9. ✓ Métriques déploiement (latence, taille)")
    print("10. ✓ Threshold Tuning (seuils optimaux)")
    print("-"*70 + "\n")


if __name__ == "__main__":
    main()
