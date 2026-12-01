# app.py — Interface Gradio : onglet Candidat (score + feedback) et onglet Recruteur (classement + synthèse).
# Toute la logique vient de extract.py, llm.py et matching.py : ici, on ne fait que l'affichage.

from pathlib import Path

import gradio as gr
import pandas as pd
from openai import APIConnectionError, AuthenticationError, OpenAIError, RateLimitError
from pydantic import ValidationError

from extract import extraire_texte_pdf
from llm import (chemin_cache_json, chemin_cache_texte, empreinte_texte, extraire_infos_cv,
                 extraire_infos_offre, generer_feedback_candidat_stream, generer_synthese_recruteur,
                 nom_cache_cv)
from matching import calculer_score

# --- Messages d'erreur en français ---
MSG_429 = ("Quota du LLM atteint (erreur 429) malgré 3 nouveaux essais. "
           "Attendez quelques minutes, ou changez LLM_MODEL dans le .env.")
MSG_OFFRE_VIDE = "L'offre est vide : collez le texte de l'offre d'emploi."

# Colonnes du tableau de classement (utilisées pour le tableau vide ET pour les résultats)
COLONNES_CLASSEMENT = ["Rang", "Fichier", "Candidat", "Score /100",
                       "Manquantes (requises)", "Manquantes (souhaitées)"]


# ======================================================================
# Fonctions utilitaires
# ======================================================================

def nom_offre_depuis_texte(texte_offre):
    """Nom de cache d'une offre collée : "offre_" + empreinte (hash) du texte."""
    return f"offre_{empreinte_texte(texte_offre)}"


def cle_cv_pour_estimation(chemin):
    """Clé de cache d'un CV (nom + hash du texte), ou None si le PDF est illisible."""
    try:
        return nom_cache_cv(Path(chemin).name, extraire_texte_pdf(chemin))
    except Exception:
        return None


def lire_cv(chemin):
    """Lit un CV PDF ; lève une erreur claire si le fichier est illisible ou sans texte."""
    nom = Path(chemin).name
    try:
        texte = extraire_texte_pdf(chemin)
    except Exception:
        raise gr.Error(f"Le fichier « {nom} » est illisible : vérifiez que c'est un PDF valide.")
    if len(texte) < 50:
        raise gr.Error(f"Aucun texte trouvé dans « {nom} » (PDF scanné ou image ?). "
                       "Utilisez un PDF contenant du texte sélectionnable.")
    return texte


def erreur_llm(e):
    """Transforme une erreur du LLM en message clair pour l'interface."""
    if isinstance(e, RateLimitError):
        return gr.Error(MSG_429)
    if isinstance(e, AuthenticationError):
        return gr.Error("Clé API refusée : vérifiez LLM_API_KEY dans le fichier .env.")
    if isinstance(e, APIConnectionError):
        return gr.Error("Impossible de joindre le service LLM : vérifiez votre connexion Internet.")
    if isinstance(e, ValidationError):
        return gr.Error("Le LLM a renvoyé deux fois une réponse mal formée. Relancez l'analyse.")
    return gr.Error(f"Erreur du service LLM : {e}")


def nb_appels(*chemins):
    """Compte les appels LLM nécessaires = nombre de résultats absents du cache."""
    return sum(1 for chemin in chemins if chemin is not None and not chemin.exists())


def texte_appels(n):
    if n == 0:
        return "💡 Cette action va consommer **0 appel LLM** (tout est déjà en cache)."
    return f"💡 Cette action va consommer **{n} appel(s) LLM** (le reste est en cache)."


def formater_score(resultat):
    """Score en grand + détail des deux parties."""
    competences = resultat["score_competences"]
    competences = "—" if competences is None else f"{competences}/100"
    return (f"# {resultat['score_final']} / 100\n"
            f"Similarité globale : **{resultat['score_global']}/100** · "
            f"Couverture des compétences : **{competences}**")


def formater_competences(resultat):
    """Listes des compétences présentes / proches / manquantes, en Markdown."""
    def liste(elements):
        return ", ".join(elements) if elements else "aucune"

    proches = [f"{r['competence']} (≈ {r['correspondance']})"
               for r in resultat["detail_requises"] + resultat["detail_souhaitees"] if r["statut"] == "proche"]
    return (f"✅ **Présentes :** {liste(resultat['presentes'])}\n\n"
            f"🟡 **Proches :** {liste(proches)}\n\n"
            f"❌ **Manquantes (requises) :** {liste(resultat['manquantes_requises'])}\n\n"
            f"❌ **Manquantes (souhaitées) :** {liste(resultat['manquantes_souhaitees'])}")


# ======================================================================
# Onglet Candidat
# ======================================================================

def estimer_candidat(fichier_cv, texte_offre):
    """Nombre d'appels que va consommer le bouton "Analyser" (recalculé à chaque changement)."""
    if not fichier_cv or not texte_offre or not texte_offre.strip():
        return "💡 « Analyser » consomme jusqu'à **3 appels LLM** : CV, offre, feedback (0 si déjà en cache)."
    cle_cv, nom_offre = cle_cv_pour_estimation(fichier_cv), nom_offre_depuis_texte(texte_offre)
    if cle_cv is None:
        return "⚠️ Ce PDF semble illisible."
    return texte_appels(nb_appels(chemin_cache_json(cle_cv), chemin_cache_json(nom_offre),
                                  chemin_cache_texte("feedback", cle_cv, nom_offre)))


def analyser_candidat(fichier_cv, texte_offre):
    """Générateur : affiche d'abord le score, puis le feedback au fur et à mesure (streaming)."""
    if not fichier_cv:
        raise gr.Error("Déposez d'abord votre CV au format PDF.")
    if not texte_offre or not texte_offre.strip():
        raise gr.Error(MSG_OFFRE_VIDE)

    texte_cv = lire_cv(fichier_cv)
    cle_cv = nom_cache_cv(Path(fichier_cv).name, texte_cv)  # nom + hash du texte
    nom_offre = nom_offre_depuis_texte(texte_offre)

    try:
        infos_cv = extraire_infos_cv(texte_cv, cle_cv)
        infos_offre = extraire_infos_offre(texte_offre, nom_offre)
    except (OpenAIError, ValidationError) as e:
        raise erreur_llm(e)

    resultat = calculer_score(infos_cv, infos_offre, texte_cv, texte_offre)
    score, competences = formater_score(resultat), formater_competences(resultat)

    # 1er affichage : score et compétences tout de suite, le feedback arrive ensuite
    yield score, competences, "*Rédaction du feedback en cours...*"

    try:
        for texte in generer_feedback_candidat_stream(infos_cv, infos_offre, resultat, cle_cv, nom_offre):
            yield score, competences, texte
    except OpenAIError as e:
        raise erreur_llm(e)


# ======================================================================
# Onglet Recruteur
# ======================================================================

def estimer_classement(texte_offre, fichiers_cv):
    """Nombre d'appels que va consommer le bouton "Classer"."""
    if not fichiers_cv or not texte_offre or not texte_offre.strip():
        return "💡 « Classer » consomme **1 appel LLM pour l'offre + 1 par nouveau CV** (0 si déjà en cache)."
    chemins = [chemin_cache_json(nom_offre_depuis_texte(texte_offre))]
    for fichier in fichiers_cv:
        cle_cv = cle_cv_pour_estimation(fichier)
        if cle_cv:  # un PDF illisible sera ignoré : il ne coûte rien
            chemins.append(chemin_cache_json(cle_cv))
    return texte_appels(nb_appels(*chemins))


def classer_cvs(texte_offre, fichiers_cv):
    """Analyse chaque CV face à l'offre et renvoie le tableau trié par score."""
    if not texte_offre or not texte_offre.strip():
        raise gr.Error(MSG_OFFRE_VIDE)
    if not fichiers_cv:
        raise gr.Error("Déposez au moins un CV au format PDF.")

    nom_offre = nom_offre_depuis_texte(texte_offre)
    try:
        infos_offre = extraire_infos_offre(texte_offre, nom_offre)
    except (OpenAIError, ValidationError) as e:
        raise erreur_llm(e)

    analyses = {}   # clé de cache du CV -> analyse ; mémorisé dans un gr.State pour la synthèse
    ignores = []    # PDF illisibles : on les signale sans bloquer les autres
    for fichier in fichiers_cv:
        nom_fichier = Path(fichier).name
        try:
            texte_cv = lire_cv(fichier)
        except gr.Error:
            ignores.append(nom_fichier)
            continue
        cle_cv = nom_cache_cv(nom_fichier, texte_cv)
        try:
            infos_cv = extraire_infos_cv(texte_cv, cle_cv)
        except (OpenAIError, ValidationError) as e:
            raise erreur_llm(e)
        resultat = calculer_score(infos_cv, infos_offre, texte_cv, texte_offre)
        analyses[cle_cv] = {"fichier": nom_fichier, "infos_cv": infos_cv, "infos_offre": infos_offre,
                            "resultat": resultat, "nom_offre": nom_offre}

    if not analyses:
        raise gr.Error("Aucun CV lisible : vérifiez que les fichiers sont des PDF contenant du texte.")

    # Tableau trié du meilleur au moins bon score
    classement = sorted(analyses.items(), key=lambda item: item[1]["resultat"]["score_final"], reverse=True)
    lignes = []
    for rang, (cle_cv, a) in enumerate(classement, start=1):
        r = a["resultat"]
        lignes.append([rang, a["fichier"], a["infos_cv"].nom, r["score_final"],
                       ", ".join(r["manquantes_requises"]) or "—",
                       ", ".join(r["manquantes_souhaitees"]) or "—"])
    tableau = pd.DataFrame(lignes, columns=COLONNES_CLASSEMENT)

    message = f"{len(analyses)} CV classé(s)."
    if ignores:
        message += f" ⚠️ Ignoré(s) car illisible(s) : {', '.join(ignores)}."

    # Liste déroulante : on AFFICHE "rang. fichier (candidat)", mais la VALEUR est la clé de cache
    choix_liste = [(f"{rang}. {a['fichier']} ({a['infos_cv'].nom})", cle_cv)
                   for rang, (cle_cv, a) in enumerate(classement, start=1)]
    choix = gr.Dropdown(choices=choix_liste, value=choix_liste[0][1])
    return tableau, analyses, choix, message


def estimer_synthese(cle_cv, analyses):
    """Nombre d'appels que va consommer le bouton "Générer la synthèse"."""
    if not analyses or cle_cv not in analyses:
        return "💡 « Générer la synthèse » consomme **1 appel LLM** par CV (0 si déjà générée)."
    return texte_appels(nb_appels(chemin_cache_texte("synthese", cle_cv, analyses[cle_cv]["nom_offre"])))


def synthese_selection(cle_cv, analyses):
    """Génère (à la demande) la synthèse recruteur du CV choisi."""
    if not analyses:
        raise gr.Error("Cliquez d'abord sur « Classer ».")
    if cle_cv not in analyses:
        raise gr.Error("Choisissez un CV dans la liste.")
    a = analyses[cle_cv]
    try:
        return generer_synthese_recruteur(a["infos_cv"], a["infos_offre"], a["resultat"], cle_cv, a["nom_offre"])
    except OpenAIError as e:
        raise erreur_llm(e)


# ======================================================================
# Construction de l'interface
# ======================================================================

# Exemples de démo à partir des fichiers de data/
CVS_DEMO = sorted(str(p) for p in Path("data/cvs").glob("*.pdf"))
OFFRES_DEMO = {p.stem: p.read_text(encoding="utf-8") for p in sorted(Path("data/offres").glob("*.txt"))}
OFFRE_DS = OFFRES_DEMO.get("offre_data_scientist_junior", "")
OFFRE_WEB = OFFRES_DEMO.get("offre_developpeur_full_stack", "")
CV_DS = "data/cvs/cv_test_data_scientist.pdf"
CV_WEB = "data/cvs/cv_test_developpeur_web.pdf"

with gr.Blocks(title="Analyseur de CV") as demo:
    gr.Markdown("# 📄 Analyseur intelligent de CV et d'offres d'emploi\n"
                "*Prototype académique — EMSI, module IA générative textuelle.*")

    # ---------------- Onglet Candidat ----------------
    with gr.Tab("Candidat"):
        with gr.Row():
            with gr.Column():
                cv_candidat = gr.File(label="Votre CV (PDF)", file_types=[".pdf"], type="filepath")
                offre_candidat = gr.Textbox(label="Offre d'emploi (collez le texte)", lines=12)
                bouton_analyser = gr.Button("Analyser", variant="primary")
                info_candidat = gr.Markdown(estimer_candidat(None, ""))
            with gr.Column():
                score_md = gr.Markdown()
                competences_md = gr.Markdown()
                feedback_md = gr.Markdown()

        gr.Examples(
            examples=[[CV_DS, OFFRE_DS], [CV_WEB, OFFRE_WEB], [CV_WEB, OFFRE_DS]],
            inputs=[cv_candidat, offre_candidat],
            label="Exemples de démo (data/)",
        )

        # Événements : estimation des appels à chaque changement, analyse au clic
        cv_candidat.change(estimer_candidat, [cv_candidat, offre_candidat], info_candidat)
        offre_candidat.change(estimer_candidat, [cv_candidat, offre_candidat], info_candidat)
        bouton_analyser.click(analyser_candidat, [cv_candidat, offre_candidat],
                              [score_md, competences_md, feedback_md]
                              ).then(estimer_candidat, [cv_candidat, offre_candidat], info_candidat)

    # ---------------- Onglet Recruteur ----------------
    with gr.Tab("Recruteur"):
        analyses_etat = gr.State({})  # résultats du classement, gardés pour la synthèse

        with gr.Row():
            offre_recruteur = gr.Textbox(label="Offre d'emploi (collez le texte)", lines=10)
            cvs_recruteur = gr.File(label="CV des candidats (plusieurs PDF)", file_types=[".pdf"],
                                    file_count="multiple", type="filepath")
        bouton_classer = gr.Button("Classer", variant="primary")
        info_classement = gr.Markdown(estimer_classement("", None))

        gr.Examples(
            examples=[[OFFRE_DS, CVS_DEMO], [OFFRE_WEB, CVS_DEMO]],
            inputs=[offre_recruteur, cvs_recruteur],
            label="Exemples de démo (data/)",
        )

        message_classement = gr.Markdown()
        tableau = gr.Dataframe(
            label="Classement des CV",
            headers=COLONNES_CLASSEMENT,
            interactive=False,
            wrap=True,  # le texte long passe à la ligne au lieu de déborder
            # Largeurs en % (total 100) : colonnes courtes étroites, compétences manquantes larges
            column_widths=["6%", "18%", "14%", "8%", "30%", "24%"],
        )

        with gr.Row():
            choix_cv = gr.Dropdown(label="CV à synthétiser", choices=[])
            bouton_synthese = gr.Button("Générer la synthèse")
        info_synthese = gr.Markdown(estimer_synthese(None, {}))
        synthese_md = gr.Markdown()

        offre_recruteur.change(estimer_classement, [offre_recruteur, cvs_recruteur], info_classement)
        cvs_recruteur.change(estimer_classement, [offre_recruteur, cvs_recruteur], info_classement)
        bouton_classer.click(classer_cvs, [offre_recruteur, cvs_recruteur],
                             [tableau, analyses_etat, choix_cv, message_classement]
                             ).then(estimer_classement, [offre_recruteur, cvs_recruteur], info_classement)
        choix_cv.change(estimer_synthese, [choix_cv, analyses_etat], info_synthese)
        bouton_synthese.click(synthese_selection, [choix_cv, analyses_etat], synthese_md
                              ).then(estimer_synthese, [choix_cv, analyses_etat], info_synthese)


if __name__ == "__main__":
    demo.launch()
