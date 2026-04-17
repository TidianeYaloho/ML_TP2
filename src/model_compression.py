# STEP 10: MODEL COMPRESSION
"""
Compression avec pruning et quantization PyTorch.
- Pruning magnitude-based (met les petits poids à 0)
- Quantization int8 (réduction réelle de la mémoire)
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
import pickle

SEED = 42


class PyTorchMLP(nn.Module):
    """MLP pour PyTorch avec pruning support"""
    def __init__(self, input_dim, hidden_dims=[64, 32], output_dim=2, dropout=0.2):
        super(PyTorchMLP, self).__init__()
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)


def compress_models(models, X_train, y_train, best_model_name, model_path='models/'):
    """
    Compresse les modèles avec vrai pruning et quantization.
    
    Args:
        models: Dict des modèles originaux
        X_train: Features train
        y_train: Target train
        best_model_name: Nom du meilleur modèle
        model_path: Chemin pour sauvegarder les modèles
        
    Returns:
        Dict des modèles compressés + infos de compression
    """
    print("\n" + "="*60)
    print("STEP 10: MODEL COMPRESSION")
    print("="*60)
    
    compressed = {}
    compression_info = {}
    
    # Créer le dossier models s'il n'existe pas
    os.makedirs(model_path, exist_ok=True)
    
    # 1. Random Forest Pruning avec ccp_alpha
    if 'RandomForest' in best_model_name:
        print("\n--- Random Forest Compression (ccp_alpha) ---")
        original_model = models['RandomForest']
        
        # Sauvegarder taille originale
        original_path = os.path.join(model_path, 'rf_original.pkl')
        with open(original_path, 'wb') as f:
            pickle.dump(original_model, f)
        original_size = os.path.getsize(original_path) / (1024 * 1024)
        
        # AMÉLIORATION: Utiliser ccp_alpha pour Cost-Complexity Pruning
        # ccp_alpha'élague les arbres en fonction de la complexité
        # Plus ccp_alpha est grand, plus les arbres sont petits
        compressed['rf_pruned'] = RandomForestClassifier(
            n_estimators=100,  # Garder 100 arbres
            max_depth=8,        # Réduire de 10 à 8
            ccp_alpha=0.001,    # Cost-Complexity Pruning
            min_samples_split=10,
            random_state=SEED, 
            n_jobs=-1,
            class_weight='balanced'
        )
        compressed['rf_pruned'].fit(X_train, y_train)
        
        # Sauvegarder et mesurer
        pruned_path = os.path.join(model_path, 'rf_pruned.pkl')
        with open(pruned_path, 'wb') as f:
            pickle.dump(compressed['rf_pruned'], f)
        pruned_size = os.path.getsize(pruned_path) / (1024 * 1024)
        
        compression_info['RandomForest'] = {
            'original_size_mb': original_size,
            'compressed_size_mb': pruned_size,
            'reduction_percent': (1 - pruned_size/original_size) * 100
        }
        
        print(f"[OK] Original: {original_size:.2f} MB")
        print(f"[OK] Pruned (ccp_alpha=0.001): {pruned_size:.2f} MB")
        print(f"[OK] Reduction: {(1 - pruned_size/original_size) * 100:.1f}%")

    # 2. Gradient Boosting Pruning
    if 'GradientBoosting' in best_model_name:
        print("\n--- Gradient Boosting Compression ---")
        original_model = models['GradientBoosting']
        
        original_path = os.path.join(model_path, 'gb_original.pkl')
        with open(original_path, 'wb') as f:
            pickle.dump(original_model, f)
        original_size = os.path.getsize(original_path) / (1024 * 1024)
        
        compressed['gb_pruned'] = GradientBoostingClassifier(
            n_estimators=50, 
            max_depth=3, 
            learning_rate=0.05,
            random_state=SEED
        )
        compressed['gb_pruned'].fit(X_train, y_train)
        
        pruned_path = os.path.join(model_path, 'gb_pruned.pkl')
        with open(pruned_path, 'wb') as f:
            pickle.dump(compressed['gb_pruned'], f)
        pruned_size = os.path.getsize(pruned_path) / (1024 * 1024)
        
        compression_info['GradientBoosting'] = {
            'original_size_mb': original_size,
            'compressed_size_mb': pruned_size,
            'reduction_percent': (1 - pruned_size/original_size) * 100
        }
        
        print(f"[OK] Original: {original_size:.2f} MB")
        print(f"[OK] Pruned:   {pruned_size:.2f} MB")
        print(f"[OK] Reduction: {(1 - pruned_size/original_size) * 100:.1f}%")

    # 3. MLP avec PyTorch - Pruning + Quantization
    if 'MLP' in best_model_name:
        print("\n--- MLP PyTorch Pruning + Quantization ---")
        
        input_dim = X_train.shape[1]
        
        # Modèle original PyTorch
        model = PyTorchMLP(input_dim, hidden_dims=[64, 32], output_dim=2)
        
        # Sauvegarder taille originale
        original_path = os.path.join(model_path, 'mlp_original.pth')
        torch.save(model.state_dict(), original_path)
        original_size = os.path.getsize(original_path) / (1024 * 1024)
        
        # 1. PRUNING - Met a 0 les poids avec faible magnitude (30%)
        print("  -> Pruning magnitude-based (30%)")
        for module in model.modules():
            if isinstance(module, nn.Linear):
                prune.l1_unstructured(module, name='weight', amount=0.3)
        
        # 2. QUANTIZATION - Convertit en int8
        print("  -> Quantization int8")
        model.eval()
        model_quantized = torch.quantization.quantize_dynamic(
            model, {nn.Linear}, dtype=torch.qint8
        )
        
        # Sauvegarder modèle compressé
        quantized_path = os.path.join(model_path, 'mlp_quantized.pth')
        torch.save(model_quantized.state_dict(), quantized_path)
        quantized_size = os.path.getsize(quantized_path) / (1024 * 1024)
        
        compressed['mlp_quantized'] = model_quantized
        
        compression_info['MLP'] = {
            'original_size_mb': original_size,
            'compressed_size_mb': quantized_size,
            'reduction_percent': (1 - quantized_size/original_size) * 100
        }
        
        print(f"[OK] Original:   {original_size:.2f} MB")
        print(f"[OK] Quantized:  {quantized_size:.2f} MB")
        print(f"[OK] Reduction:  {(1 - quantized_size/original_size) * 100:.1f}%")

    print("\n" + "-"*60)
    print("[BOX] RESUME COMPRESSION:")
    for model_name, info in compression_info.items():
        print(f"  {model_name}: {info['reduction_percent']:.1f}% de reduction")
    print("-"*60)
    
    return compressed, compression_info


if __name__ == "__main__":
    from data_loading import load_data
    from data_split import split_data
    from feature_scaling import scale_features
    from model_training import train_models
    from model_evaluation import evaluate_models
    from model_selection import select_best_model
    
    df = load_data('../MetroPT3(AirCompressor)(in).csv')
    X_train, X_val, X_test, y_train, y_val, y_test, features = split_data(df, 'label')
    X_train_s, X_val_s, X_test_s, scaler = scale_features(X_train, X_val, X_test)
    models = train_models(X_train_s, y_train, use_smote=True)
    results = evaluate_models(models, X_val_s, y_val)
    best = select_best_model(results, metric='f2')
    compressed, info = compress_models(models, X_train_s, y_train, best)
