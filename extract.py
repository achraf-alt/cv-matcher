# extract.py — Lecture d'un PDF et extraction de son texte nettoyé.

import re
from pathlib import Path

import pymupdf


def extraire_texte_pdf(chemin):
    """Lit un fichier PDF et renvoie son texte nettoyé."""
    # Ouvrir le PDF ; le "with" le referme automatiquement à la fin
    with pymupdf.open(chemin) as doc:
        # Récupérer le texte de chaque page et tout assembler
        texte = "\n".join(page.get_text() for page in doc)

    # Nettoyage ligne par ligne : espaces multiples -> un seul espace
    lignes = []
    for ligne in texte.splitlines():
        ligne = re.sub(r"\s+", " ", ligne).strip()
        lignes.append(ligne)
    texte = "\n".join(lignes)

    # Remplacer 3 sauts de ligne ou plus par 2 (au maximum une ligne vide)
    texte = re.sub(r"\n{3,}", "\n\n", texte)

    return texte.strip()


# Ce bloc ne s'exécute que si on lance directement : python extract.py
if __name__ == "__main__":
    dossier = Path("data/cvs")
    fichiers = sorted(dossier.glob("*.pdf"))

    if not fichiers:
        print(f"Aucun PDF trouvé dans {dossier}/")

    for fichier in fichiers:
        texte = extraire_texte_pdf(fichier)
        print("=" * 60)
        print(f"{fichier.name} ({len(texte)} caractères)")
        print("=" * 60)
        print(texte[:500])
        print()
