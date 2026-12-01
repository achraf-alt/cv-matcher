# verif_extraction.py — Vérifie que chaque valeur extraite par le LLM (JSON dans data/cache/)
# apparaît bien dans le document source. Sert à détecter les hallucinations. Aucun appel au LLM.

import json
import re
from pathlib import Path

from extract import extraire_texte_pdf


def normaliser(texte):
    """Met en minuscules et supprime tous les espaces ("HTML / CSS" -> "html/css")."""
    return "".join(texte.lower().split())


def trouver_source(nom):
    """Retrouve le document d'origine d'un JSON du cache (même nom, sans extension ni empreinte)."""
    nom = re.sub(r"_[0-9a-f]{12}$", "", nom)  # "cv_test_..._3f9a1c2b4d5e" -> "cv_test_..."
    for chemin in [Path("data/cvs") / f"{nom}.pdf",
                   Path("data/offres") / f"{nom}.txt",
                   Path("data/offres") / f"{nom}.pdf"]:
        if chemin.exists():
            return chemin
    return None


def lire_texte(chemin):
    """Lit un PDF avec extract.py, ou un .txt directement."""
    if chemin.suffix == ".pdf":
        return extraire_texte_pdf(chemin)
    return chemin.read_text(encoding="utf-8")


def lister_valeurs(donnee):
    """Récupère toutes les valeurs texte non vides d'un JSON (même dans les listes et sous-objets)."""
    if isinstance(donnee, str):
        return [donnee] if donnee else []
    if isinstance(donnee, dict):
        donnee = donnee.values()
    valeurs = []
    for element in donnee:
        valeurs += lister_valeurs(element)
    return valeurs


if __name__ == "__main__":
    total = 0
    absentes = []  # liste de (fichier, valeur)

    for fichier_json in sorted(Path("data/cache").glob("*.json")):
        source = trouver_source(fichier_json.stem)
        if source is None:
            print(f"{fichier_json.name} : document source introuvable, ignoré.")
            continue

        texte = normaliser(lire_texte(source))
        valeurs = lister_valeurs(json.loads(fichier_json.read_text(encoding="utf-8")))

        nb_absentes = 0
        for valeur in valeurs:
            if normaliser(valeur) not in texte:
                absentes.append((fichier_json.name, valeur))
                nb_absentes += 1
        total += len(valeurs)
        print(f"{fichier_json.name} : {len(valeurs)} valeurs vérifiées, {nb_absentes} absente(s)")

    print("\n===== RÉSUMÉ =====")
    print(f"Valeurs vérifiées : {total}")
    print(f"Valeurs absentes  : {len(absentes)}")
    for fichier, valeur in absentes:
        print(f"  - [{fichier}] {valeur}")
