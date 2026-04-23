"""
build_livrable.py
=================
Génère automatiquement le dossier livrable propre pour l'enseignant.

Usage:
    python build_livrable.py
    python build_livrable.py --nom "YALOHO_Tidiane"

Le dossier TP2_<NOM>/ sera créé à côté du dossier courant.
"""

import os
import shutil
import argparse
import zipfile
from pathlib import Path

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

# Fichiers/dossiers à INCLURE dans le livrable
INCLUDE_FILES = [
    "main.py",
    "requirements.txt",
    "README.md",
]

INCLUDE_DIRS = [
    "src",
    "figures",
    "rapport",
]

# Fichiers/dossiers à toujours EXCLURE (même s'ils sont dans un dossier inclus)
EXCLUDE_PATTERNS = [
    "__pycache__",
    "*.pyc",
    "*.pyo",
    ".git",
    ".gitignore",
    "*.pkl",          # modèles binaires (regénérés à l'exécution)
    "*.csv",          # dataset trop lourd
    "*.zip",          # archives
    "TP2_ML_ENV",     # environnement virtuel
    "venv",
    ".env",
]


def should_exclude(path: Path) -> bool:
    """Retourne True si le fichier/dossier doit être exclu."""
    import fnmatch
    name = path.name
    for pattern in EXCLUDE_PATTERNS:
        if fnmatch.fnmatch(name, pattern):
            return True
        if name == pattern:
            return True
    return False


def copy_dir_filtered(src: Path, dst: Path):
    """Copie récursive d'un dossier en excluant les patterns définis."""
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if should_exclude(item):
            print(f"  ⏭  Exclu : {item.relative_to(src.parent.parent)}")
            continue
        target = dst / item.name
        if item.is_dir():
            copy_dir_filtered(item, target)
        else:
            shutil.copy2(item, target)
            print(f"  ✓  {item.relative_to(src.parent.parent)}")


def build_livrable(nom: str, create_zip: bool = True):
    base_dir = Path(__file__).parent.resolve()
    livrable_name = f"TP2_{nom}"
    livrable_dir = base_dir.parent / livrable_name  # un niveau au-dessus du projet

    print("\n" + "=" * 60)
    print(f"  📦 Construction du livrable : {livrable_name}/")
    print("=" * 60)

    # Supprimer si déjà existant
    if livrable_dir.exists():
        shutil.rmtree(livrable_dir)
        print(f"  🗑  Ancien dossier supprimé : {livrable_dir}")

    livrable_dir.mkdir(parents=True)

    # ── Copier les fichiers racine ──
    print("\n📄 Fichiers racine :")
    for filename in INCLUDE_FILES:
        src = base_dir / filename
        if src.exists():
            shutil.copy2(src, livrable_dir / filename)
            print(f"  ✓  {filename}")
        else:
            print(f"  ⚠  Introuvable : {filename}")

    # ── Copier les dossiers ──
    for dirname in INCLUDE_DIRS:
        src = base_dir / dirname
        if src.exists():
            print(f"\n📁 Dossier : {dirname}/")
            copy_dir_filtered(src, livrable_dir / dirname)
        else:
            print(f"\n⚠  Dossier introuvable : {dirname}/ (ignoré)")

    # ── Créer le ZIP ──
    if create_zip:
        zip_path = base_dir.parent / f"{livrable_name}.zip"
        print(f"\n📦 Création du ZIP : {zip_path.name}")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for file in livrable_dir.rglob("*"):
                if file.is_file():
                    arcname = file.relative_to(base_dir.parent)
                    zf.write(file, arcname)
                    print(f"  ✓  {arcname}")
        zip_size_mb = zip_path.stat().st_size / (1024 * 1024)
        print(f"\n  ✅ ZIP créé : {zip_path}")
        print(f"  📏 Taille : {zip_size_mb:.2f} MB")

    # ── Résumé ──
    total_files = sum(1 for _ in livrable_dir.rglob("*") if _.is_file())
    total_size_kb = sum(f.stat().st_size for f in livrable_dir.rglob("*") if f.is_file()) / 1024

    print("\n" + "=" * 60)
    print("  ✅ LIVRABLE GÉNÉRÉ AVEC SUCCÈS")
    print("=" * 60)
    print(f"  📂 Dossier  : {livrable_dir}")
    print(f"  📄 Fichiers : {total_files}")
    print(f"  📏 Taille   : {total_size_kb:.1f} KB")
    if create_zip:
        print(f"  📦 ZIP      : {zip_path}")
    print()
    print("  ⚠  N'oublie pas :")
    print("     1. Mettre ton NOM dans rapport/Rapport_TP2.md")
    print("     2. Convertir rapport/Rapport_TP2.md en PDF")
    print("     3. Vérifier que python main.py tourne chez toi avant d'envoyer")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Génère le livrable TP2 propre pour l'enseignant.")
    parser.add_argument(
        "--nom",
        type=str,
        default="NomPrenom",
        help="Ton nom (ex: --nom 'YALOHO_Tidiane') pour nommer le dossier livrable"
    )
    parser.add_argument(
        "--no-zip",
        action="store_true",
        help="Ne pas créer de ZIP (juste le dossier)"
    )
    args = parser.parse_args()

    # Nettoyer le nom (remplacer espaces par _)
    nom_clean = args.nom.strip().replace(" ", "_")

    build_livrable(nom=nom_clean, create_zip=not args.no_zip)
