# verif_extraction.py — Vérifie que chaque valeur extraite par le LLM (JSON dans data/cache/, version courante
# des prompts) apparaît bien dans le document source. Sert à détecter les hallucinations. Aucun appel au LLM.

import json
import re
from pathlib import Path

from extract import ErreurLecture, lire_document, verifier_offre
from llm import VERSION_PROMPTS

DOSSIERS_SOURCES = [Path("data/cvs"), Path("data/test/cvs"), Path("data/offres"), Path("data/test/offres")]
CHAMPS_CALCULES = {"annees_experience_total", "niveau", "annees_experience_min", "niveau_requis"}


def normaliser(texte):
    """Minuscules, sans espaces ni tirets/puces ("HTML / CSS" -> "html/css", "- Python" -> "python")."""
    return re.sub(r"[\s\-–•]", "", texte.lower())


def trouver_source(nom):
    """Retrouve le document d'origine d'un JSON du cache : "cv_x_<empreinte>__v2" -> data/cvs/cv_x.pdf (ou .docx, .txt)."""
    nom = nom.removesuffix(f"__{VERSION_PROMPTS}")
    nom = re.sub(r"_[0-9a-f]{12}$", "", nom)  # retire l'empreinte du texte
    for dossier in DOSSIERS_SOURCES:
        for extension in (".pdf", ".docx", ".txt"):
            if (dossier / f"{nom}{extension}").exists():
                return dossier / f"{nom}{extension}"
    return None


def lire_texte(chemin):
    """Même lecture que l'application : CV avec lire_document, offre nettoyée avec verifier_offre."""
    if "offres" in chemin.parts:
        return verifier_offre(chemin.read_text(encoding="utf-8"))
    return lire_document(chemin)


def lister_valeurs(donnee, cle_parent=None):
    """Récupère toutes les valeurs texte non vides d'un JSON (même dans les listes et sous-objets)."""
    if cle_parent in CHAMPS_CALCULES:
        return []
    if isinstance(donnee, str):
        return [donnee] if donnee else []
    valeurs = []
    if isinstance(donnee, dict):
        for cle_enfant, valeur in donnee.items():
            valeurs += lister_valeurs(valeur, cle_enfant)
    elif isinstance(donnee, list):
        for element in donnee:
            valeurs += lister_valeurs(element, cle_parent)
    return valeurs


if __name__ == "__main__":
    total = 0
    absentes = []  # liste de (fichier, valeur)

    for fichier_json in sorted(Path("data/cache").glob(f"*__{VERSION_PROMPTS}.json")):
        source = trouver_source(fichier_json.stem)
        if source is None:
            print(f"{fichier_json.name} : document source introuvable (offre collée ?), ignoré.")
            continue
        try:
            texte = normaliser(lire_texte(source))
        except ErreurLecture as erreur:
            print(f"{fichier_json.name} : source illisible ({erreur}), ignoré.")
            continue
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
