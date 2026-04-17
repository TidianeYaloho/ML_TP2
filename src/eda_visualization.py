# STEP 2c: EDA VISUALIZATION
"""
Visualisation des patterns avant panne pour valider les features.
"""

import matplotlib.pyplot as plt
import pandas as pd
import os

# Créer dossier pour les figures
os.makedirs('figures', exist_ok=True)


def plot_pre_failure_patterns(df, sensor, failure_date, window_hours=48, save=True):
    """
    Visualise un capteur 48h avant une panne.
    Permet de valider que les features capturent bien le signal.
    
    Args:
        df: DataFrame avec index temporel et features
        sensor: Nom du capteur à visualiser
        failure_date: Date de la panne (string ou timestamp)
        window_hours: Heures avant la panne à visualiser
        save: Sauvegarder la figure
    """
    start = pd.Timestamp(failure_date) - pd.Timedelta(hours=window_hours)
    end = pd.Timestamp(failure_date)
    
    # Sous-ensemble
    subset = df.loc[start:end].copy()
    
    if len(subset) == 0:
        print(f"[WARN] Pas de donnees pour {sensor} autour de {failure_date}")
        return
    
    fig, axes = plt.subplots(4, 1, figsize=(14, 10))
    fig.suptitle(f'{sensor} - {window_hours}h avant panne ({failure_date})', fontsize=14, fontweight='bold')
    
    # 1. Signal brut
    axes[0].plot(subset.index, subset[sensor], 'b-', linewidth=1)
    axes[0].axvline(pd.Timestamp(failure_date), color='r', linestyle='--', linewidth=2, label='Panne')
    axes[0].set_ylabel('Signal brut')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 2. Moyennes mobiles (differentes fenetres)
    if f'{sensor}_ma_short' in subset.columns:
        axes[1].plot(subset.index, subset[f'{sensor}_ma_short'], label='1min', alpha=0.8)
    if f'{sensor}_ma_medium' in subset.columns:
        axes[1].plot(subset.index, subset[f'{sensor}_ma_medium'], label='10min', alpha=0.8)
    if f'{sensor}_ma_long' in subset.columns:
        axes[1].plot(subset.index, subset[f'{sensor}_ma_long'], label='1h', alpha=0.8)
    axes[1].axvline(pd.Timestamp(failure_date), color='r', linestyle='--', linewidth=2)
    axes[1].set_ylabel('Moyennes mobiles')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # 3. Ecart-type mobile
    if f'{sensor}_std_short' in subset.columns:
        axes[2].plot(subset.index, subset[f'{sensor}_std_short'], 'g-', label='1min', alpha=0.8)
    if f'{sensor}_std_medium' in subset.columns:
        axes[2].plot(subset.index, subset[f'{sensor}_std_medium'], 'orange', label='10min', alpha=0.8)
    axes[2].axvline(pd.Timestamp(failure_date), color='r', linestyle='--', linewidth=2)
    axes[2].set_ylabel('Écart-type')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    # 4. Difference (taux de variation)
    if f'{sensor}_diff' in subset.columns:
        axes[3].plot(subset.index, subset[f'{sensor}_diff'], 'purple', alpha=0.7)
        axes[3].axhline(0, color='k', linestyle='-', alpha=0.3)
    axes[3].axvline(pd.Timestamp(failure_date), color='r', linestyle='--', linewidth=2)
    axes[3].set_ylabel('Différence (t-1)')
    axes[3].set_xlabel('Temps')
    axes[3].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save:
        filename = f'figures/eda_{sensor}_{pd.Timestamp(failure_date).date()}.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"[OK] Figure sauvegardee: {filename}")
    
    plt.close()


def visualize_all_failures(df, sensor='TP2', n_examples=3):
    """
    Visualise les patterns pour les N premières pannes.
    
    Args:
        df: DataFrame avec labels
        sensor: Capteur à visualiser
        n_examples: Nombre de pannes à visualiser
    """
    from label_creation import FAILURE_PERIODS
    
    print("\n" + "="*60)
    print("STEP 2c: EDA VISUALIZATION - Patterns Pré-Panne")
    print("="*60)
    
    print(f"\n[GRAPH] Generation des visualisations pour {sensor}...")

    for i, (start, end) in enumerate(FAILURE_PERIODS[:n_examples]):
        print(f"\n  Panne {i+1}: {start}")
        plot_pre_failure_patterns(df, sensor, start, window_hours=48)

    print(f"\n[OK] {n_examples} visualisations generees dans 'figures/'")


if __name__ == "__main__":
    from data_loading import load_data
    from temporal_features import create_temporal_features
    from label_creation import create_labels
    
    df = load_data('../MetroPT3(AirCompressor)(in).csv')
    df = create_temporal_features(df)
    df = create_labels(df)
    
    visualize_all_failures(df, sensor='TP2', n_examples=2)
