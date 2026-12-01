# llm.py — Appels au LLM : extraction d'informations structurées (JSON) depuis un CV ou une offre.

import hashlib
import json
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError
from pydantic import BaseModel, ValidationError

# --- Configuration (lue depuis le .env, jamais en dur) ---
load_dotenv()
client = OpenAI(api_key=os.getenv("LLM_API_KEY"), base_url=os.getenv("LLM_BASE_URL"))
MODELE = os.getenv("LLM_MODEL")

DOSSIER_CACHE = Path("data/cache")
ATTENTES_429 = [5, 10, 20]  # secondes d'attente avant chaque nouvel essai (backoff)
TEMPERATURE_EXTRACTION = 0    # extraction : réponse la plus stable possible
TEMPERATURE_REDACTION = 0.3   # feedback : texte naturel, mais sans créativité


# --- Modèles Pydantic : la "forme" exacte attendue pour le JSON ---
class Experience(BaseModel):
    poste: str = ""
    entreprise: str = ""
    duree: str = ""
    description: str = ""


class InfosCV(BaseModel):
    nom: str = ""
    titre: str = ""
    competences: list[str] = []
    experiences: list[Experience] = []
    formation: list[str] = []
    langues: list[str] = []


class InfosOffre(BaseModel):
    titre: str = ""
    competences_requises: list[str] = []
    competences_souhaitees: list[str] = []
    experience_requise: str = ""
    diplome: str = ""
    langues: list[str] = []


# --- Prompts system : consignes strictes pour le LLM ---
PROMPT_CV = """Tu es un assistant qui extrait les informations d'un CV.
Réponds UNIQUEMENT avec un objet JSON valide, sans aucun texte avant ou après, sans balises ```.
Utilise EXACTEMENT ce schéma (mêmes clés, mêmes types) :
{
  "nom": "texte",
  "titre": "texte",
  "competences": ["texte", ...],
  "experiences": [{"poste": "texte", "entreprise": "texte", "duree": "texte", "description": "texte"}, ...],
  "formation": ["texte", ...],
  "langues": ["texte", ...]
}
Règles :
- N'invente rien : utilise uniquement les informations présentes dans le CV.
- Si une information est absente, mets "" pour un texte et [] pour une liste.
- Une compétence = un élément de liste court (ex : "Python", "SQL").
- Dans "competences", inclus AUSSI les outils et technologies cités ailleurs dans le CV :
  dans les expériences, les projets et entre parenthèses (ex : "XGBoost" dans "Prédiction du churn avec XGBoost").
- Recopie les intitulés de poste, de diplôme et d'entreprise exactement tels qu'ils sont écrits, sans les reformuler."""

PROMPT_OFFRE = """Tu es un assistant qui extrait les informations d'une offre d'emploi.
Réponds UNIQUEMENT avec un objet JSON valide, sans aucun texte avant ou après, sans balises ```.
Utilise EXACTEMENT ce schéma (mêmes clés, mêmes types) :
{
  "titre": "texte",
  "competences_requises": ["texte", ...],
  "competences_souhaitees": ["texte", ...],
  "experience_requise": "texte",
  "diplome": "texte",
  "langues": ["texte", ...]
}
Règles :
- N'invente rien : utilise uniquement les informations présentes dans l'offre.
- Si une information est absente, mets "" pour un texte et [] pour une liste.
- Une compétence = un élément de liste court (ex : "Python", "SQL").
- Inclus dans "competences_requises" ou "competences_souhaitees" TOUTES les technologies citées dans l'offre,
  même au milieu d'une phrase ou entre parenthèses (ex : "Python (Pandas, scikit-learn)" donne "Python", "Pandas", "scikit-learn")."""


def envoyer_requete(messages, temperature, stream=False):
    """Envoie la requête au LLM et renvoie la réponse brute.
    En cas d'erreur 429, réessaie après 5 s, puis 10 s, puis 20 s (backoff)."""
    for essai in range(len(ATTENTES_429) + 1):
        try:
            return client.chat.completions.create(
                model=MODELE,
                messages=messages,
                temperature=temperature,
                stream=stream,
            )
        except RateLimitError:
            if essai == len(ATTENTES_429):
                print("Erreur 429 : limite de requêtes toujours atteinte, abandon.")
                raise
            attente = ATTENTES_429[essai]
            print(f"Erreur 429 (trop de requêtes), nouvel essai dans {attente} s...")
            time.sleep(attente)


def appeler_llm(messages, temperature=TEMPERATURE_EXTRACTION):
    """Envoie les messages et renvoie le texte complet de la réponse."""
    reponse = envoyer_requete(messages, temperature)
    return reponse.choices[0].message.content or ""


def retirer_raisonnement(texte):
    """Enlève le raisonnement <think>...</think>, y compris un bloc pas encore refermé (streaming)."""
    texte = re.sub(r"<think>.*?</think>", "", texte, flags=re.DOTALL)
    return texte.split("<think>")[0].strip()


def nettoyer_json(texte):
    """Enlève le raisonnement <think>...</think>, les ```json et le texte autour du JSON."""
    texte = retirer_raisonnement(texte)
    debut = texte.find("{")
    fin = texte.rfind("}")
    if debut == -1 or fin == -1:
        return texte  # pas de JSON trouvé : Pydantic signalera l'erreur
    return texte[debut : fin + 1]


def empreinte_texte(texte):
    """Empreinte (hash) courte d'un texte : même texte -> même empreinte. Les espaces en trop sont ignorés."""
    texte_normalise = " ".join(texte.split())
    return hashlib.sha256(texte_normalise.encode("utf-8")).hexdigest()[:12]


def nom_cache_cv(nom_fichier, texte_cv):
    """Clé de cache d'un CV : nom du fichier + empreinte du texte (deux "CV.pdf" différents ne se mélangent pas)."""
    nom = Path(nom_fichier).stem.replace(".", "_")  # pas de point : il serait pris pour une extension
    return f"{nom}_{empreinte_texte(texte_cv)}"


def chemin_cache_json(nom_fichier):
    """Chemin du cache d'une extraction : data/cache/<nom sans extension>.json."""
    return DOSSIER_CACHE / f"{Path(nom_fichier).stem}.json"


def extraire_avec_llm(texte, prompt_system, modele_pydantic, nom_fichier=None):
    """Logique commune : cache -> appel LLM -> nettoyage -> validation Pydantic (+1 nouvel essai)."""
    # 1) Cache : si le résultat existe déjà, on le relit sans appeler le LLM
    chemin_cache = None
    if nom_fichier:
        chemin_cache = chemin_cache_json(nom_fichier)
        if chemin_cache.exists():
            print(f"(cache) lecture de {chemin_cache}")
            return modele_pydantic.model_validate_json(chemin_cache.read_text(encoding="utf-8"))

    # 2) Appel au LLM
    messages = [
        {"role": "system", "content": prompt_system},
        {"role": "user", "content": texte},
    ]
    reponse = appeler_llm(messages)

    # 3) Nettoyage + validation ; si invalide, on redemande UNE seule fois
    try:
        infos = modele_pydantic.model_validate_json(nettoyer_json(reponse))
    except ValidationError as erreur:
        print("JSON invalide, on redemande une fois au LLM...")
        messages.append({"role": "assistant", "content": reponse})
        messages.append({
            "role": "user",
            "content": f"Ta réponse n'est pas un JSON valide ({erreur.error_count()} erreur(s)). "
                       "Renvoie UNIQUEMENT le JSON corrigé, avec le schéma exact.",
        })
        reponse = appeler_llm(messages)
        infos = modele_pydantic.model_validate_json(nettoyer_json(reponse))

    # 4) Enregistrement dans le cache
    if chemin_cache:
        DOSSIER_CACHE.mkdir(parents=True, exist_ok=True)
        chemin_cache.write_text(infos.model_dump_json(indent=2), encoding="utf-8")

    return infos


def extraire_infos_cv(texte_cv, nom_fichier=None):
    """Extrait les infos d'un CV (objet InfosCV). nom_fichier sert de clé de cache."""
    return extraire_avec_llm(texte_cv, PROMPT_CV, InfosCV, nom_fichier)


def extraire_infos_offre(texte_offre, nom_fichier=None):
    """Extrait les infos d'une offre (objet InfosOffre). nom_fichier sert de clé de cache."""
    return extraire_avec_llm(texte_offre, PROMPT_OFFRE, InfosOffre, nom_fichier)


# ======================================================================
# Génération de feedback (texte rédigé à partir des données structurées)
# ======================================================================

# Règles de fidélité aux données, ajoutées aux deux prompts (voir resultats/hallucinations.md)
REGLES_FIDELITE = """
Règles de fidélité aux données :
- Ne déduis jamais le statut d'un diplôme (obtenu ou en cours) ni un niveau de langue s'ils ne sont pas écrits : reprends les informations telles quelles.
- Respecte la distinction entre compétences requises et compétences souhaitées.
- Ne conseille pas d'ajouter une information déjà présente dans le CV.
- Pour les pistes de formation, cite des types de ressources (cours en ligne, projet Kaggle, certification...) plutôt que des titres précis.
- Ne qualifie jamais la nature du poste (stage, CDI, alternance...) si elle n'est pas écrite dans l'offre ; parle simplement du poste."""

PROMPT_FEEDBACK_CANDIDAT = """Tu es un conseiller en recrutement bienveillant.
Tu aides un candidat à comprendre son score de compatibilité avec une offre d'emploi.
Tu reçois en JSON : le CV structuré, l'offre structurée et le résultat d'un matching automatique.

Rédige en français, environ 250 mots, en Markdown, avec exactement ces 4 sections :
### Votre score
Explique simplement le score (comment il est calculé, ce qu'il signifie).
### Vos points forts pour cette offre
### Compétences à développer
D'abord les compétences REQUISES manquantes, puis les SOUHAITÉES manquantes.
Pour chacune, une piste concrète (projet personnel, cours en ligne, certification...).
### Conseils pour votre CV
2 ou 3 conseils de reformulation pour mieux mettre en valeur ce qui existe DÉJÀ dans le CV.

Règles strictes :
- Appuie-toi UNIQUEMENT sur les données fournies.
- N'invente JAMAIS une expérience, un projet, une compétence ou un diplôme absent du CV.
- Ne recalcule pas et ne modifie pas le score.
- Ton bienveillant et concret, vouvoiement, sans jargon inutile.""" + REGLES_FIDELITE

PROMPT_SYNTHESE_RECRUTEUR = """Tu es un assistant pour recruteur.
Tu reçois en JSON : le CV structuré d'un candidat, l'offre structurée et le résultat d'un matching automatique.

Rédige en français une synthèse de 4 à 5 lignes maximum, avec exactement ce format :
**Adéquation :** score et appréciation en une phrase.
**Points forts :** ...
**Points de vigilance :** ...
**Recommandation :** ...

Règles strictes :
- Appuie-toi UNIQUEMENT sur les données fournies.
- N'invente JAMAIS une expérience, une compétence ou un diplôme absent du CV.
- Ne recalcule pas et ne modifie pas le score.
- Style factuel et neutre.""" + REGLES_FIDELITE


def preparer_donnees(infos_cv, infos_offre, resultat_matching):
    """Construit le message "user" : CV, offre et résultat du matching, en JSON lisible."""
    requises = resultat_matching["detail_requises"]
    souhaitees = resultat_matching["detail_souhaitees"]

    matching = {
        "score_final_sur_100": resultat_matching["score_final"],
        "calcul_du_score": "50 % similarité globale des textes + 50 % couverture des compétences "
                           "(compétences requises comptées double)",
        "similarite_globale_sur_100": resultat_matching["score_global"],
        "couverture_competences_sur_100": resultat_matching["score_competences"],
        "competences_presentes": resultat_matching["presentes"],
        "competences_proches": [f"{r['competence']} (le CV mentionne : {r['correspondance']})"
                                for r in requises + souhaitees if r["statut"] == "proche"],
        "competences_requises_manquantes": resultat_matching["manquantes_requises"],
        "competences_souhaitees_manquantes": resultat_matching["manquantes_souhaitees"],
    }
    cv = infos_cv.model_dump()
    cv["statut_diplome"] = statut_diplome(infos_cv.formation)  # donnée explicite (anti-déduction)

    donnees = {"cv": cv, "offre": infos_offre.model_dump(), "resultat_matching": matching}
    return json.dumps(donnees, ensure_ascii=False, indent=2)


def statut_diplome(formation):
    """Statut du diplôme seulement s'il est écrit dans le CV ; sinon "non précisé dans le CV"."""
    texte = " ".join(formation).lower()
    if "en cours" in texte:
        return "en cours (écrit dans le CV)"
    if "obtenu" in texte:
        return "obtenu (écrit dans le CV)"
    return "non précisé dans le CV"


def chemin_cache_texte(prefixe, nom_cv, nom_offre):
    """Chemin du cache d'un texte généré : data/cache/<prefixe>_<cv>__<offre>.txt (ou None)."""
    if not nom_cv or not nom_offre:
        return None
    return DOSSIER_CACHE / f"{prefixe}_{Path(nom_cv).stem}__{Path(nom_offre).stem}.txt"


def generer_feedback_candidat_stream(infos_cv, infos_offre, resultat_matching, nom_cv=None, nom_offre=None):
    """Générateur : renvoie (yield) le feedback de plus en plus complet, au fur et à mesure de l'écriture."""
    # Cache : si le feedback existe déjà, on le renvoie en une fois
    chemin = chemin_cache_texte("feedback", nom_cv, nom_offre)
    if chemin and chemin.exists():
        yield chemin.read_text(encoding="utf-8")
        return

    messages = [
        {"role": "system", "content": PROMPT_FEEDBACK_CANDIDAT},
        {"role": "user", "content": preparer_donnees(infos_cv, infos_offre, resultat_matching)},
    ]
    flux = envoyer_requete(messages, TEMPERATURE_REDACTION, stream=True)

    texte_brut = ""
    for morceau in flux:
        # Chaque morceau contient quelques mots (ou rien du tout)
        if morceau.choices and morceau.choices[0].delta.content:
            texte_brut += morceau.choices[0].delta.content
            yield retirer_raisonnement(texte_brut)  # texte complet depuis le début (format attendu par Gradio)

    # Fin du flux : on enregistre le texte final dans le cache
    texte = retirer_raisonnement(texte_brut)
    if chemin and texte:
        DOSSIER_CACHE.mkdir(parents=True, exist_ok=True)
        chemin.write_text(texte, encoding="utf-8")


def generer_feedback_candidat(infos_cv, infos_offre, resultat_matching, nom_cv=None, nom_offre=None):
    """Version sans streaming : on parcourt le générateur jusqu'au bout et on garde le texte final."""
    texte = ""
    for texte in generer_feedback_candidat_stream(infos_cv, infos_offre, resultat_matching, nom_cv, nom_offre):
        pass
    return texte


def generer_synthese_recruteur(infos_cv, infos_offre, resultat_matching, nom_cv=None, nom_offre=None):
    """Synthèse de 4-5 lignes pour un recruteur (avec cache)."""
    chemin = chemin_cache_texte("synthese", nom_cv, nom_offre)
    if chemin and chemin.exists():
        return chemin.read_text(encoding="utf-8")

    messages = [
        {"role": "system", "content": PROMPT_SYNTHESE_RECRUTEUR},
        {"role": "user", "content": preparer_donnees(infos_cv, infos_offre, resultat_matching)},
    ]
    texte = retirer_raisonnement(appeler_llm(messages, TEMPERATURE_REDACTION))

    if chemin and texte:
        DOSSIER_CACHE.mkdir(parents=True, exist_ok=True)
        chemin.write_text(texte, encoding="utf-8")
    return texte


# Test sur UNE seule paire CV x offre (2 appels LLM au maximum, extraction lue depuis le cache)
if __name__ == "__main__":
    from extract import extraire_texte_pdf
    from matching import calculer_score

    cv = Path("data/cvs/cv_test_data_scientist.pdf")
    offre = Path("data/offres/offre_data_scientist_junior.txt")
    texte_cv = extraire_texte_pdf(cv)
    texte_offre = offre.read_text(encoding="utf-8")

    cle_cv = nom_cache_cv(cv.name, texte_cv)  # clé de cache : nom + hash du texte
    infos_cv = extraire_infos_cv(texte_cv, cle_cv)
    infos_offre = extraire_infos_offre(texte_offre, offre.name)
    resultat = calculer_score(infos_cv, infos_offre, texte_cv, texte_offre)
    print(f"Modèle : {MODELE} | score : {resultat['score_final']}/100")

    print("\n===== FEEDBACK CANDIDAT (streaming) =====\n")
    deja_affiche = ""
    for texte in generer_feedback_candidat_stream(infos_cv, infos_offre, resultat, cle_cv, offre.name):
        print(texte[len(deja_affiche):], end="", flush=True)  # on n'affiche que la partie nouvelle
        deja_affiche = texte

    print("\n\n===== SYNTHÈSE RECRUTEUR =====\n")
    print(generer_synthese_recruteur(infos_cv, infos_offre, resultat, cle_cv, offre.name))
