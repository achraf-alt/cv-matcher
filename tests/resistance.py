# tests/resistance.py — Test de résistance : analyse COMPLÈTE (la fonction du bouton « Analyser » de app.py)
# sur des documents difficiles (data/test/resistance/, créés par tests/creer_cas_resistance.py).
# - Extraction : vrai LLM, puis cache (relancer le script ne coûte plus rien).
# - Feedback : vrai LLM seulement pour le vrai CV ; ailleurs, texte simulé (économie de quota).
# - Dernier cas : LLM entièrement en panne (erreur 429 simulée), 0 appel.
# Résultat : tableau dans le terminal et dans resultats/resistance.md.   Lancer :  python tests/resistance.py
import json
import re
import sys
import tempfile
import time
from html import unescape
from pathlib import Path

import httpx
from openai import RateLimitError

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

import app  # noqa: E402
import llm  # noqa: E402

D = RACINE / "data/test/resistance"
OFFRE_DS = (RACINE / "data/offres/offre_data_scientist_junior.txt").read_text(encoding="utf-8")
CV_DS = RACINE / "data/cvs/cv_test_data_scientist.pdf"
CV_REEL = RACINE / "data/test/cvs/CV_Achraf_Lakbidi_PFE.pdf"
JOURNAL = RACINE / llm.DOSSIER_LOGS / "extractions.jsonl"
FEEDBACK_SIMULE = "Feedback simulé (test de résistance : aucun appel au LLM pour ce texte)."

# (cas, CV, offre, mode)   mode : "simule" (feedback simulé), "llm" (vrai feedback), "panne" (LLM en panne simulée)
CAS = [
    ("CV très dense (1 page, 621 mots)", D / "cv_tres_dense_1page.pdf", OFFRE_DS, "simule"),
    ("CV de 5 pages", D / "cv_5_pages.pdf", OFFRE_DS, "simule"),
    ("CV en arabe", D / "cv_arabe.pdf", OFFRE_DS, "simule"),
    ("CV presque vide (6 mots)", D / "cv_presque_vide.pdf", OFFRE_DS, "simule"),
    ("CV avec tableaux (PDF)", D / "cv_tableaux.pdf", OFFRE_DS, "simule"),
    ("PDF corrompu", D / "pdf_corrompu.pdf", OFFRE_DS, "simule"),
    ("Offre très longue (2 pages)", CV_DS, (D / "offre_tres_longue.txt").read_text(encoding="utf-8"), "simule"),
    ("Offre en anglais, jargon", CV_DS, (D / "offre_anglais_jargon.txt").read_text(encoding="utf-8"), "simule"),
    ("Vrai CV (1 page dense)", CV_REEL, OFFRE_DS, "llm"),
    ("Vrai CV, LLM en panne (429 simulé)", CV_REEL, OFFRE_DS, "panne"),
]

creation_reelle = llm.client.chat.completions.create
feedback_reel = app.generer_feedback_candidat_stream
appels = []


def creation_comptee(*args, **kwargs):
    appels.append(kwargs.get("model"))
    return creation_reelle(*args, **kwargs)


def creation_en_panne(*args, **kwargs):
    requete = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    raise RateLimitError("Rate limit exceeded (simulé)", response=httpx.Response(429, request=requete), body=None)


def feedback_simule(*args, **kwargs):
    yield FEEDBACK_SIMULE


def lignes_journal():
    return JOURNAL.read_text(encoding="utf-8").splitlines() if JOURNAL.exists() else []


def dernieres_extractions(cv, offre):
    """Dernières extractions réelles du CV et de l'offre dans le journal (s'ils ont été lus depuis le cache)."""
    try:
        cles = [llm.nom_cache_cv(Path(cv).name, app.lire_document(cv, ocr=False)),
                app.nom_offre_depuis_texte(app.verifier_offre(offre))]
    except app.ErreurLecture:
        return []
    lignes = [json.loads(l) for l in lignes_journal() if l.startswith("{") and l.endswith("}")]
    resultat = []
    for cle in cles:
        trouvees = [l for l in lignes if l["evenement"] == "extraction" and l["document"] == cle]
        resultat += [{**l, "finish_reason": f"{'CV' if cle == cles[0] else 'offre'} {l['finish_reason']}"}
                     for l in trouvees[-1:]]
    return resultat


def lancer(cas, cv, offre, mode):
    """Analyse complète d'un cas ; renvoie une ligne du tableau (dict)."""
    llm.client.chat.completions.create = creation_en_panne if mode == "panne" else creation_comptee
    app.generer_feedback_candidat_stream = feedback_simule if mode == "simule" else feedback_reel
    cache_d_origine, attente_d_origine = llm.DOSSIER_CACHE, llm.ATTENTES_429
    if mode == "panne":     # cache vide pour forcer l'appel (en panne) ; pas d'attente entre les essais
        llm.DOSSIER_CACHE, llm.ATTENTES_429 = Path(tempfile.mkdtemp()), [0, 0]
    debut_journal, debut_appels, debut = len(lignes_journal()), len(appels), time.perf_counter()
    try:
        sorties = list(app.analyser_candidat(str(cv), offre))
        score_html, competences_html, feedback = sorties[-1]
        plantage = None
    except Exception as erreur:   # ne devrait jamais arriver : c'est précisément ce que l'on teste
        plantage = f"{type(erreur).__name__}: {erreur}"
    finally:
        llm.DOSSIER_CACHE, llm.ATTENTES_429 = cache_d_origine, attente_d_origine
    duree = time.perf_counter() - debut
    nouvelles = [json.loads(l) for l in lignes_journal()[debut_journal:] if l.startswith("{") and l.endswith("}")]
    extractions = [l for l in nouvelles if l["evenement"] == "extraction"]
    if not extractions and mode != "panne":   # tout venait du cache : chiffres de la dernière extraction réelle
        extractions = dernieres_extractions(cv, offre)
    details = ", ".join(f"{l['finish_reason']} ({(l.get('usage') or {}).get('completion_tokens', '?')} tokens)"
                        for l in extractions) or ("aucune (LLM en panne simulée)" if mode == "panne"
                                               else "aucune (refusé à la lecture)")
    ligne = {"cas": cas, "appels": len(appels) - debut_appels, "duree": f"{duree:.0f} s", "extraction": details}
    if plantage:
        return {**ligne, "resultat": f"**PLANTAGE** : {plantage}", "plan_b": "-"}
    texte = unescape(score_html)
    if "carte-erreur" in texte:
        message = re.sub(r"<[^>]+>", " ", texte).replace("Analyse impossible", "").strip()
        return {**ligne, "resultat": f"refusé, message clair : « {' '.join(message.split())} »", "plan_b": "non"}
    score = re.search(r"--valeur:([\d.]+)", texte).group(1)
    plan_b = [quoi for quoi in ("du CV", "de l'offre") if f"Analyse simplifiée {quoi}" in texte]
    if llm.MESSAGE_SECOURS in feedback:
        plan_b.append("feedback")
    nb_presentes = competences_html.count("chip-presente")
    source_feedback = ("secours Python" if llm.MESSAGE_SECOURS in feedback
                       else "simulé" if FEEDBACK_SIMULE in feedback else "LLM")
    return {**ligne, "resultat": f"score {float(score):.1f}/100, {nb_presentes} compétence(s) présente(s), "
                                 f"feedback : {source_feedback}",
            "plan_b": ("oui : " + ", ".join(plan_b)) if plan_b else "non"}


def main():
    lignes = []
    for cas, cv, offre, mode in CAS:
        if not Path(cv).exists():   # vrai CV exclu de Git (données personnelles) : absent sur un autre PC
            print(f"\n===== {cas} : fichier absent, cas ignoré =====")
            continue
        print(f"\n===== {cas} =====")
        lignes.append(lancer(cas, cv, offre, mode))
        print(lignes[-1])
    tableau = ["| Cas testé | Résultat | Plan B utilisé | Extraction (finish_reason, tokens) | Appels LLM | Durée |",
               "|---|---|---|---|---|---|"]
    tableau += [f"| {l['cas']} | {l['resultat']} | {l['plan_b']} | {l['extraction']} | {l['appels']} | {l['duree']} |"
                for l in lignes]
    plantages = sum("PLANTAGE" in l["resultat"] for l in lignes)
    bilan = f"**{len(lignes) - plantages} cas sur {len(lignes)} sans plantage. Appels LLM réels : {len(appels)}.**"
    print("\n" + "\n".join(tableau) + "\n\n" + bilan.replace("**", ""))
    (RACINE / "resultats/resistance.md").write_text(
        "# Test de résistance (tests/resistance.py)\n\n*Généré automatiquement. Documents fictifs créés par "
        "`tests/creer_cas_resistance.py` (sauf le vrai CV). Feedback simulé sauf pour le vrai CV, pour économiser "
        "le quota ; les pannes du feedback sont testées par `tests/test_pannes_llm.py`.*\n\n"
        + "\n".join(tableau) + "\n\n" + bilan + "\n", encoding="utf-8")
    return plantages == 0


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
