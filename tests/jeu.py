# tests/jeu.py — Chargement du jeu de données : lecture + extraction (avec cache).
# Un document déjà extrait n'appelle JAMAIS le LLM. Si le quota est atteint, on s'arrête proprement.

import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

from openai import RateLimitError  # noqa: E402

from extract import ErreurLecture, lire_document, verifier_offre  # noqa: E402
from llm import (ExtractionImpossible, QuotaJournalierAtteint, extraire_infos_cv, extraire_infos_offre,  # noqa: E402
                 nom_cache_cv)

CALIBRAGE = (RACINE / "data/cvs", RACINE / "data/offres")
TEST = (RACINE / "data/test/cvs", RACINE / "data/test/offres")


class QuotaAtteint(Exception):
    """Le LLM refuse les requêtes (quota du jour) : on arrête et on reprendra demain grâce au cache."""


def _extraire(fonction, texte, cle_cache):
    """secours=False : le banc doit mesurer l'extraction par le LLM, jamais le plan B sans le dire."""
    try:
        return fonction(texte, cle_cache, secours=False)
    except (RateLimitError, QuotaJournalierAtteint) as erreur:   # tous les modèles saturés, ou quota du jour
        raise QuotaAtteint(str(erreur)) from erreur


def charger_cvs(dossier):
    """Liste de dict : nom, texte, infos (ou None), erreur (message de lecture, ou None)."""
    resultats = []
    for fichier in sorted(Path(dossier).iterdir()):
        entree = {"nom": fichier.stem, "fichier": fichier.name, "texte": "", "infos": None, "erreur": None}
        try:
            entree["texte"] = lire_document(fichier)
            entree["infos"] = _extraire(extraire_infos_cv, entree["texte"], nom_cache_cv(fichier.name, entree["texte"]))
        except (ErreurLecture, ExtractionImpossible) as erreur:
            entree["erreur"] = str(erreur)
        resultats.append(entree)
    return resultats


def charger_offres(dossier):
    """Liste de dict : nom, texte (nettoyé), infos (ou None), erreur (offre refusée, ou None)."""
    resultats = []
    for fichier in sorted(Path(dossier).glob("*.txt")):
        entree = {"nom": fichier.stem, "fichier": fichier.name, "texte": "", "infos": None, "erreur": None}
        try:
            entree["texte"] = verifier_offre(fichier.read_text(encoding="utf-8"))
            entree["infos"] = _extraire(extraire_infos_offre, entree["texte"], fichier.name)
        except (ErreurLecture, ExtractionImpossible) as erreur:
            entree["erreur"] = str(erreur)
        resultats.append(entree)
    return resultats
