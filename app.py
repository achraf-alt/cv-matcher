# app.py — Interface Gradio : onglet Candidat (score + feedback) et onglet Recruteur (classement + synthèse).
# Toute la logique vient de extract.py, llm.py et matching.py : ici, on ne fait que l'affichage.

import time
import traceback
from functools import lru_cache
from html import escape
from pathlib import Path
from urllib.parse import quote

import gradio as gr

from extract import MIN_CARACTERES, ErreurLecture, lire_document, verifier_offre
from llm import (MESSAGE_SECOURS, chemin_cache_json, chemin_cache_texte, empreinte_texte, extraire_cv_et_offre,
                 extraire_infos_cv, extraire_infos_offre, generer_feedback_candidat_stream,
                 generer_synthese_recruteur, nom_cache_cv)
from matching import calculer_score
from verification import detecter_injection, verifier_texte_genere

FORMATS_CV = [".pdf", ".docx", ".txt"]

DOSSIER_ASSETS = Path("assets")


@lru_cache  # chaque fichier n'est lu qu'une fois
def icone(nom):
    """Icône Lucide (assets/icons/<nom>.svg) insérée en SVG inline.
    Le SVG dessine avec stroke="currentColor" : il prend la couleur du texte qui l'entoure."""
    svg = (DOSSIER_ASSETS / "icons" / f"{nom}.svg").read_text(encoding="utf-8")
    svg = svg[svg.index("<svg"):]  # le commentaire de licence reste dans le fichier, pas dans la page
    return svg.replace('class="lucide', 'aria-hidden="true" class="icone lucide', 1)


def variables_icones_boutons():
    """Un bouton Gradio n'accepte que du texte : son icône est dessinée en CSS (voir style.css).
    Ici, on fournit seulement au CSS l'image de chaque icône, sous forme de "data URI" (le fichier SVG
    encodé dans le texte de la page) : aucun fichier à servir, tout fonctionne hors ligne."""
    boutons = {"bouton-analyser": "scan-search", "bouton-classer": "list-ordered", "bouton-synthese": "clipboard-list"}
    regles = []
    for elem_id, nom in boutons.items():
        svg = (DOSSIER_ASSETS / "icons" / f"{nom}.svg").read_text(encoding="utf-8")
        regles.append(f'#{elem_id} {{ --icone-bouton: url("data:image/svg+xml,{quote(svg)}"); }}')
    return "<style>\n" + "\n".join(regles) + "\n</style>"


def titre_section(nom_icone, texte):
    """Petit titre avec icône, placé au-dessus d'un champ."""
    return f'<div class="titre-section">{icone(nom_icone)}<span>{texte}</span></div>'


# ======================================================================
# Fonctions utilitaires (logique inchangée)
# ======================================================================

def nom_offre_depuis_texte(texte_offre):
    """Nom de cache d'une offre collée : "offre_" + empreinte (hash) du texte."""
    return f"offre_{empreinte_texte(texte_offre)}"


def cle_cv_pour_estimation(chemin):
    """Clé de cache d'un CV (nom + hash du texte), ou None s'il faut un OCR (lent) ou si le fichier est illisible."""
    try:
        return nom_cache_cv(Path(chemin).name, lire_document(chemin, ocr=False))
    except ErreurLecture:
        return None


MSG_INATTENDU = ("Erreur inattendue pendant l'analyse. Vos fichiers ne sont pas en cause : relancez l'analyse ; "
                 "le détail technique est affiché dans le terminal du serveur.")


def bandeaux_analyse(infos_cv=None, infos_offre=None, texte_cv=""):
    """Avertissements discrets à afficher avec le score : plan B (LLM sans réponse), CV très court."""
    bandeaux = []
    for infos, quoi in ((infos_cv, "du CV"), (infos_offre, "de l'offre")):
        if infos is not None and infos.plan_b:
            bandeaux.append(f"Analyse simplifiée {quoi} : le modèle de langage n'a pas répondu ({infos.plan_b}). "
                            "Compétences repérées avec le dictionnaire de synonymes.")
    if texte_cv and len(texte_cv) < MIN_CARACTERES:
        bandeaux.append("CV très court : le résultat est peu fiable.")
    return bandeaux


def nb_appels(*chemins):
    """Compte les appels LLM nécessaires = nombre de résultats absents du cache."""
    return sum(1 for chemin in chemins if chemin is not None and not chemin.exists())


def afficher_temps(etape, debut):
    """Affiche dans le terminal la durée d'une étape, et renvoie l'heure actuelle (début de l'étape suivante)."""
    maintenant = time.perf_counter()
    print(f"[temps] {etape:<34} {maintenant - debut:6.2f} s")
    return maintenant


def texte_appels(n):
    if n == 0:
        return "Cette action va consommer **0 appel LLM** (tout est déjà en cache)."
    return f"Cette action va consommer **{n} appel(s) LLM** (le reste est en cache)."


# ======================================================================
# Affichage HTML : jauge, badges, tableau, cartes (aucune logique métier)
# ======================================================================

def niveau_score(score):
    """Échelle commune à la jauge et au tableau : (classe CSS, libellé)."""
    if score >= 70:
        return "bon", "Bonne adéquation"
    if score >= 40:
        return "moyen", "Moyenne"
    return "faible", "Faible"


def html_chips(elements, classe):
    """Une liste de textes -> badges colorés. escape() empêche un texte d'être lu comme du HTML."""
    if not elements:
        return '<span class="chip-vide">aucune</span>'
    return "".join(f'<span class="chip chip-{classe}">{escape(e)}</span>' for e in elements)


def html_barre(libelle, valeur):
    """Petite barre de progression pour un sous-score."""
    texte, largeur = ("—", 0) if valeur is None else (f"{valeur}/100", valeur)
    return (f'<div><div class="sous-score-ligne"><span>{libelle}</span><strong>{texte}</strong></div>'
            f'<div class="barre"><div class="barre-remplie" style="width:{largeur}%"></div></div></div>')


NOMS_PARTIES = {"competences": "Compétences", "profil": "Similarité des profils",
                "experience": "Expérience", "langues": "Langues"}


def html_score(resultat, alertes_injection=(), bandeaux=()):
    """Jauge circulaire (couleur selon le score) + les 4 parties du score avec leur poids et leur explication."""
    score = resultat["score_final"]
    classe, libelle = niveau_score(score)
    barres = ""
    for nom, partie in resultat["parties"].items():
        if partie["score"] is None:
            libelle_partie = f"{NOMS_PARTIES[nom]} (non évaluée)"
        else:
            libelle_partie = f"{NOMS_PARTIES[nom]} · {partie['poids_effectif'] * 100:.0f} %"
        barres += html_barre(libelle_partie, partie["score"])
        barres += f'<span class="detail-partie">{escape(partie["detail"])}</span>'
    if resultat.get("plafond_applique"):
        barres += (f'<span class="detail-partie">Score plafonné à {resultat["plafond"]:.1f} '
                   f'(calcul : {resultat["score_brut"]:.1f}) : seulement {resultat["couverture_requises"]:.0f} % '
                   f'des compétences requises couvertes</span>')
    alerte = "".join(f'<p class="alerte-discrete">{escape(b)}</p>' for b in bandeaux)
    if alertes_injection:
        alerte += ('<p class="alerte-discrete">Instruction suspecte détectée dans le CV et ignorée : '
                   f'« {escape(alertes_injection[0][:90])} »</p>')
    return f"""
<div class="carte carte-score">
  <div class="jauge niveau-{classe}" style="--valeur:{score}">
    <div class="jauge-centre">
      <span class="jauge-nombre">{score:.1f}</span>
      <span class="jauge-sur">/ 100</span>
    </div>
  </div>
  <div class="score-details niveau-{classe}">
    <span class="pastille">{libelle}</span>
    {barres}
  </div>
  {alerte}
</div>"""


def html_alertes_texte(alertes):
    """Avertissement discret sous un texte généré, si la vérification automatique a trouvé un problème."""
    if not alertes:
        return ""
    points = "\n".join(f"> - {a}" for a in alertes)
    return f"\n\n> **Vérification automatique** — à relire avant d'utiliser ce texte :\n{points}"


def html_competences(resultat):
    """Carte des compétences : vert = présentes, orange = proches, rouge / gris = manquantes.
    Une compétence trouvée dans une expérience (et non dans la liste de compétences) est indiquée."""
    toutes = resultat["detail_requises"] + resultat["detail_souhaitees"]
    presentes = [r["competence"] + (" · via expérience" if r["source"] == "expérience" else "")
                 for r in toutes if r["statut"] == "présente"]
    proches = [f"{r['competence']} ≈ {r['correspondance']}" for r in toutes if r["statut"] == "proche"]
    groupes = [  # (icône, titre, compétences, classe de couleur)
        ("circle-check", "Présentes", presentes, "presente"),
        ("circle-dot", "Proches", proches, "proche"),
        ("circle-x", "Manquantes — requises", resultat["manquantes_requises"], "requise"),
        ("circle-x", "Manquantes — souhaitées", resultat["manquantes_souhaitees"], "souhaitee"),
    ]
    contenu = "".join(f'<div class="groupe"><div class="groupe-titre titre-{classe}">{icone(nom)}{titre}</div>'
                      f'<div class="chips">{html_chips(elements, classe)}</div></div>'
                      for nom, titre, elements, classe in groupes)
    note = ('<p class="note">Aucune liste de compétences dans l\'offre : les exigences sont ses missions.</p>'
            if resultat.get("exigences_depuis_missions") else "")
    return f'<div class="carte"><h3>Compétences</h3>{contenu}{note}</div>'


def html_etape(numero, nom_icone, titre, detail):
    """Une étape de la carte « Comment ça marche »."""
    return (f'<div class="etape"><span class="etape-icone">{icone(nom_icone)}</span>'
            f'<div><span class="etape-num">Étape {numero}</span><strong>{titre}</strong>'
            f'<span class="etape-detail">{detail}</span></div></div>')


HTML_COMMENT_CA_MARCHE = f"""
<div class="carte">
  <h3>Comment ça marche</h3>
  {html_etape(1, "upload", "Déposez votre CV", "PDF, DOCX ou TXT (un PDF scanné est lu par OCR, plus lentement)")}
  {html_etape(2, "clipboard-paste", "Collez l'offre d'emploi", "ou choisissez un exemple de démonstration ci-dessous")}
  {html_etape(3, "gauge", "Obtenez votre score et vos conseils", "compétences présentes et manquantes, feedback personnalisé")}
  <p class="note">Le score est calculé en Python (jamais par le LLM) : compétences 50 %, similarité des profils 20 %,
  expérience 20 %, langues 10 %. Le feedback est rédigé par un LLM à partir de ces seuls résultats, puis relu
  automatiquement.</p>
</div>"""

NB_ETAPES = 4


def html_etat(numero, texte):
    """Carte de progression affichée pendant l'analyse : « Étape 2 sur 4 — Analyse du CV et de l'offre… »."""
    return f"""
<div class="carte carte-etat">
  <span class="spinner" aria-hidden="true"></span>
  <div class="etat-texte">
    <span class="etape-num">Étape {numero} sur {NB_ETAPES}</span>
    <strong>{texte}</strong>
    <div class="barre"><div class="barre-remplie" style="width:{numero / NB_ETAPES * 100:.0f}%"></div></div>
  </div>
</div>"""


def html_erreur(message):
    """Carte unique de message d'erreur : elle REMPLACE la carte de progression (pas de double badge « Erreur »)."""
    return (f'<div class="carte carte-erreur" role="alert"><span class="erreur-icone">{icone("circle-x")}</span>'
            f'<div><strong>Analyse impossible</strong><p>{escape(message)}</p></div></div>')


HTML_CLASSEMENT_VIDE = ('<div class="carte vide-centre">Le classement des candidats apparaîtra ici '
                        'après avoir cliqué sur « Classer les candidats ».</div>')


def html_classement(classement, ignores, bandeaux=()):
    """Tableau HTML du classement : rang dans un cercle coloré, score coloré, compétences manquantes en badges.
    Le sous-titre indique le nombre de candidats analysés (et les PDF illisibles ignorés)."""
    n = len(classement)
    sous_titre = f"{n} candidat analysé" if n == 1 else f"{n} candidats analysés"
    if ignores:
        sous_titre += f" · ignoré(s) car illisible(s) : {escape(', '.join(ignores))}"
    lignes = ""
    for rang, (_, a) in enumerate(classement, start=1):
        r = a["resultat"]
        classe, libelle = niveau_score(r["score_final"])
        couleur_rang = {1: "premier", 2: "deuxieme"}.get(rang, "suivant")  # vert, bleu, puis gris
        suspect = '<span class="chip chip-requise">instruction suspecte</span>' if a.get("injection") else ""
        if a["infos_cv"].plan_b:
            suspect += f'<span class="chip chip-souhaitee" title="{escape(a["infos_cv"].plan_b)}">analyse simplifiée</span>'
        lignes += f"""
<tr>
  <td class="rang"><span class="rang-cercle rang-{couleur_rang}">{rang}</span></td>
  <td><strong>{escape(a["infos_cv"].nom or "Nom non trouvé")}</strong><span class="fichier">{escape(a["fichier"])}
      · {escape(a["infos_cv"].niveau)}, {a["infos_cv"].annees_experience_total:g} an(s)</span>{suspect}</td>
  <td class="niveau-{classe}"><span class="pastille" title="{libelle}">{r["score_final"]:.1f}</span></td>
  <td><div class="chips">{html_chips(r["manquantes_requises"], "requise")}</div></td>
  <td><div class="chips">{html_chips(r["manquantes_souhaitees"], "souhaitee")}</div></td>
</tr>"""
    return f"""
<div class="carte">
  <h3 class="titre-icone">{icone("list-ordered")}Classement des candidats</h3>
  <p class="sous-titre">{sous_titre}</p>
  {"".join(f'<p class="alerte-discrete">{escape(b)}</p>' for b in bandeaux)}
  <table class="classement">
    <colgroup><col style="width:9%"><col style="width:22%"><col style="width:11%"><col style="width:33%"><col style="width:25%"></colgroup>
    <thead><tr><th>Rang</th><th>Candidat</th><th>Score</th><th>Manquantes (requises)</th><th>Manquantes (souhaitées)</th></tr></thead>
    <tbody>{lignes}</tbody>
  </table>
</div>"""


def html_entete():
    """Bandeau d'en-tête ; le logo SVG est inséré directement dans la page (aucun fichier à télécharger)."""
    logo = (DOSSIER_ASSETS / "logo.svg").read_text(encoding="utf-8")
    return f"""
<div class="entete">
  <div class="entete-logo">{logo}</div>
  <div>
    <h1>Analyseur intelligent de CV</h1>
    <p>Analyse sémantique de l'adéquation entre un CV et une offre d'emploi</p>
    <div class="badges">
      <span class="badge">Embeddings e5</span>
      <span class="badge">LLM via OpenRouter</span>
      <span class="badge">Gradio</span>
    </div>
  </div>
</div>"""


HTML_PIED = """
<div class="pied">
  Projet de module <strong>IA générative textuelle</strong> — EMSI — 5e année IA &amp; Sciences des Données —
  <strong>Achraf Lakbidi &amp; Anas Belaid</strong>
</div>"""


# ======================================================================
# Onglet Candidat
# ======================================================================

def estimer_candidat(fichier_cv, texte_offre):
    """Nombre d'appels que va consommer le bouton "Analyser" (recalculé à chaque changement)."""
    if not fichier_cv or not texte_offre or not texte_offre.strip():
        return "« Analyser » consomme jusqu'à **3 appels LLM** : CV, offre, feedback (0 si déjà en cache)."
    try:
        nom_offre = nom_offre_depuis_texte(verifier_offre(texte_offre))
    except ErreurLecture as erreur:
        return str(erreur)
    cle_cv = cle_cv_pour_estimation(fichier_cv)
    if cle_cv is None:
        return "PDF scanné ou illisible : l'analyse tentera une lecture par OCR (plus lente), puis jusqu'à 3 appels LLM."
    return texte_appels(nb_appels(chemin_cache_json(cle_cv), chemin_cache_json(nom_offre),
                                  chemin_cache_texte("feedback", cle_cv, nom_offre)))


def analyser_candidat(fichier_cv, texte_offre):
    """Générateur : affiche d'abord le score, puis le feedback au fur et à mesure (streaming).
    Aucune erreur ne remonte à Gradio : un problème s'affiche dans UNE carte de message, à la place
    de la carte de progression (seul un fichier illisible ou une offre trop courte empêche l'analyse)."""
    feedback_cache = gr.Markdown(visible=False)
    try:
        yield from etapes_analyse_candidat(fichier_cv, texte_offre)
    except ErreurLecture as erreur:           # fichier illisible, offre vide ou trop courte : message prévu
        yield html_erreur(str(erreur)), "", feedback_cache
    except Exception:                         # imprévu : message simple ici, détail dans le terminal
        traceback.print_exc()
        yield html_erreur(MSG_INATTENDU), "", feedback_cache


def etapes_analyse_candidat(fichier_cv, texte_offre):
    """Les 4 étapes de l'analyse candidat (voir analyser_candidat pour la gestion des erreurs)."""
    if not fichier_cv:
        raise ErreurLecture("Déposez d'abord votre CV (PDF, DOCX ou TXT).")
    texte_offre = verifier_offre(texte_offre)   # nettoyée ; refusée si vide ou trop courte

    print("\n[temps] ===== Nouvelle analyse =====")
    cache_feedback_vide = gr.Markdown(visible=False)  # on cache l'éventuel feedback d'une analyse précédente
    t = debut = time.perf_counter()

    # Étape 1 : lecture du CV (OCR si PDF scanné)
    yield html_etat(1, "Lecture du CV…"), "", cache_feedback_vide
    texte_cv = lire_document(fichier_cv)
    injection = detecter_injection(texte_cv)
    cle_cv = nom_cache_cv(Path(fichier_cv).name, texte_cv)  # nom + hash du texte
    nom_offre = nom_offre_depuis_texte(texte_offre)
    t = afficher_temps("Lecture du CV", t)

    # Étape 2 : extraction du CV et de l'offre, EN PARALLÈLE (plan B sans LLM si le LLM ne répond pas)
    yield html_etat(2, "Analyse du CV et de l'offre…"), "", cache_feedback_vide
    infos_cv, infos_offre = extraire_cv_et_offre(texte_cv, cle_cv, texte_offre, nom_offre)
    t = afficher_temps("Extraction CV + offre (parallèle)", t)

    # Étape 3 : matching (embeddings, sans LLM)
    yield html_etat(3, "Calcul du score…"), "", cache_feedback_vide
    resultat = calculer_score(infos_cv, infos_offre)
    t = afficher_temps("Matching (score)", t)
    score = html_score(resultat, injection, bandeaux_analyse(infos_cv, infos_offre, texte_cv))
    competences = html_competences(resultat)
    titre = "## Votre feedback personnalisé\n\n"

    # Étape 4 : jauge et compétences tout de suite, puis le feedback au fur et à mesure (streaming).
    # Si le LLM échoue, llm.py renvoie un feedback minimal calculé en Python (jamais d'erreur ici).
    yield score, competences, gr.Markdown(titre + "*Étape 4 sur 4 — Rédaction du feedback…*", visible=True)
    premier_mot, texte = False, ""
    for texte in generer_feedback_candidat_stream(infos_cv, infos_offre, resultat, cle_cv, nom_offre):
        if not premier_mot and texte.strip():
            premier_mot = True
            afficher_temps("Feedback : premier mot affiché", t)
        yield score, competences, titre + texte
    # Vérification automatique du texte rédigé par le LLM (0 appel) ; inutile pour le feedback de secours
    if not texte.startswith(MESSAGE_SECOURS):
        alertes = verifier_texte_genere(texte, infos_cv, texte_cv, resultat)
        if alertes:
            print(f"[vérification] {len(alertes)} point(s) à relire : {alertes}")
            yield score, competences, titre + texte + html_alertes_texte(alertes)
    afficher_temps("Feedback : texte complet", t)
    afficher_temps("TOTAL", debut)


# ======================================================================
# Onglet Recruteur
# ======================================================================

def estimer_classement(texte_offre, fichiers_cv):
    """Nombre d'appels que va consommer le bouton "Classer"."""
    if not fichiers_cv or not texte_offre or not texte_offre.strip():
        return "« Classer » consomme **1 appel LLM pour l'offre + 1 par nouveau CV** (0 si déjà en cache)."
    try:
        chemins = [chemin_cache_json(nom_offre_depuis_texte(verifier_offre(texte_offre)))]
    except ErreurLecture as erreur:
        return str(erreur)
    for fichier in fichiers_cv:
        cle_cv = cle_cv_pour_estimation(fichier)
        if cle_cv:  # un PDF illisible sera ignoré : il ne coûte rien
            chemins.append(chemin_cache_json(cle_cv))
    return texte_appels(nb_appels(*chemins))


def classer_cvs(texte_offre, fichiers_cv, progress=gr.Progress()):
    """Analyse chaque CV face à l'offre et renvoie le classement trié par score.
    progress : barre de progression fournie automatiquement par Gradio.
    En cas de problème : une carte de message à la place du tableau (aucune erreur Gradio)."""
    try:
        return etapes_classement(texte_offre, fichiers_cv, progress)
    except ErreurLecture as erreur:
        return html_erreur(str(erreur)), {}, gr.Dropdown(choices=[], value=None)
    except Exception:
        traceback.print_exc()
        return html_erreur(MSG_INATTENDU), {}, gr.Dropdown(choices=[], value=None)


def etapes_classement(texte_offre, fichiers_cv, progress):
    texte_offre = verifier_offre(texte_offre)   # nettoyée ; refusée si vide ou trop courte
    if not fichiers_cv:
        raise ErreurLecture("Déposez au moins un CV (PDF, DOCX ou TXT).")

    progress(0, desc="Analyse de l'offre…")
    nom_offre = nom_offre_depuis_texte(texte_offre)
    infos_offre = extraire_infos_offre(texte_offre, nom_offre)   # plan B sans LLM si le LLM ne répond pas

    analyses = {}   # clé de cache du CV -> analyse ; mémorisé dans un gr.State pour la synthèse
    ignores = []    # fichiers illisibles : on les signale sans bloquer les autres
    for i, fichier in enumerate(fichiers_cv, start=1):
        nom_fichier = Path(fichier).name
        progress(i / (len(fichiers_cv) + 1), desc=f"Analyse du CV {i} sur {len(fichiers_cv)}…")
        try:
            texte_cv = lire_document(fichier)
        except ErreurLecture:
            ignores.append(nom_fichier)
            continue
        cle_cv = nom_cache_cv(nom_fichier, texte_cv)
        infos_cv = extraire_infos_cv(texte_cv, cle_cv)
        resultat = calculer_score(infos_cv, infos_offre)
        analyses[cle_cv] = {"fichier": nom_fichier, "infos_cv": infos_cv, "infos_offre": infos_offre,
                            "resultat": resultat, "nom_offre": nom_offre, "texte_cv": texte_cv,
                            "injection": bool(detecter_injection(texte_cv))}

    if not analyses:
        raise ErreurLecture("Aucun CV lisible : vérifiez que les fichiers sont des PDF, DOCX ou TXT contenant du texte.")

    # Classement du meilleur au moins bon score
    classement = sorted(analyses.items(), key=lambda item: item[1]["resultat"]["score_final"], reverse=True)

    # Liste déroulante : on AFFICHE "rang. fichier (candidat)", mais la VALEUR est la clé de cache
    choix_liste = [(f"{rang}. {a['fichier']} ({a['infos_cv'].nom})", cle_cv)
                   for rang, (cle_cv, a) in enumerate(classement, start=1)]
    choix = gr.Dropdown(choices=choix_liste, value=choix_liste[0][1])
    return html_classement(classement, ignores, bandeaux_analyse(infos_offre=infos_offre)), analyses, choix


def estimer_synthese(cle_cv, analyses):
    """Nombre d'appels que va consommer le bouton "Générer la synthèse"."""
    if not analyses or cle_cv not in analyses:
        return "« Générer la synthèse » consomme **1 appel LLM** par CV (0 si déjà générée)."
    return texte_appels(nb_appels(chemin_cache_texte("synthese", cle_cv, analyses[cle_cv]["nom_offre"])))


def synthese_selection(cle_cv, analyses, progress=gr.Progress()):
    """Génère (à la demande) la synthèse recruteur du CV choisi."""
    if not analyses:
        return gr.Markdown("Cliquez d'abord sur « Classer les candidats ».", visible=True)
    if cle_cv not in analyses:
        return gr.Markdown("Choisissez un CV dans la liste.", visible=True)
    progress(0.5, desc="Rédaction de la synthèse…")
    a = analyses[cle_cv]
    # Si le LLM échoue, llm.py renvoie une synthèse minimale calculée en Python (jamais d'erreur ici)
    texte = generer_synthese_recruteur(a["infos_cv"], a["infos_offre"], a["resultat"], cle_cv, a["nom_offre"])
    alertes = ([] if texte.startswith(MESSAGE_SECOURS)
               else verifier_texte_genere(texte, a["infos_cv"], a["texte_cv"], a["resultat"]))   # 0 appel
    titre = f"## Synthèse — {a['infos_cv'].nom or a['fichier']}\n\n"
    return gr.Markdown(titre + texte + html_alertes_texte(alertes), visible=True)


# ======================================================================
# Thème : couleurs EMSI, police Inter (avec polices système de secours hors ligne)
# ======================================================================

VERT_EMSI = gr.themes.Color(
    c50="#ecf7f0", c100="#d1ecda", c200="#a6d9b7", c300="#73c08e", c400="#45a467", c500="#26894b",
    c600="#1e7b3c", c700="#186431", c800="#144f28", c900="#103f21", c950="#082414", name="vert_emsi")
BLEU_EMSI = gr.themes.Color(
    c50="#eef2f9", c100="#d6dff0", c200="#aebfe1", c300="#7f98cc", c400="#5573b3", c500="#3a5896",
    c600="#2c467c", c700="#1f3864", c800="#192d50", c900="#13223d", c950="#0b1424", name="bleu_emsi")

THEME = gr.themes.Soft(
    primary_hue=VERT_EMSI,
    secondary_hue=BLEU_EMSI,
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "Segoe UI", "sans-serif"],
).set(
    # Texte secondaire : le gris par défaut (neutral_400) n'atteint que 2.56:1 sur fond blanc ;
    # neutral_600 donne 7.6:1 (seuil WCAG AA : 4.5). En mode sombre, neutral_400 reste lisible.
    body_text_color_subdued="*neutral_600",
    body_text_color_subdued_dark="*neutral_400",
    button_primary_background_fill="*primary_600",
    button_primary_background_fill_hover="*primary_700",
    button_primary_text_color="white",
    button_primary_background_fill_dark="*primary_600",
    button_primary_background_fill_hover_dark="*primary_500",
    block_shadow="0 1px 3px rgba(0,0,0,0.06), 0 6px 16px rgba(0,0,0,0.05)",
    block_shadow_dark="0 2px 12px rgba(0,0,0,0.45)",
)


# ======================================================================
# Construction de l'interface
# ======================================================================

# Exemples de démo à partir des fichiers de data/
# Tous les CV de démonstration, sauf le PDF scanné (son OCR prend plusieurs secondes à chaque lecture)
CVS_DEMO = sorted(str(p) for p in Path("data/cvs").iterdir()
                  if p.suffix in FORMATS_CV and p.stem != "cv_scanne")
OFFRES_DEMO = {p.stem: p.read_text(encoding="utf-8") for p in sorted(Path("data/offres").glob("*.txt"))}
OFFRE_DS = OFFRES_DEMO.get("offre_data_scientist_junior", "")
OFFRE_WEB = OFFRES_DEMO.get("offre_developpeur_full_stack", "")
CV_DS = "data/cvs/cv_test_data_scientist.pdf"
CV_WEB = "data/cvs/cv_test_developpeur_web.pdf"

with gr.Blocks(title="Analyseur intelligent de CV — EMSI") as demo:
    gr.HTML(html_entete(), padding=False)

    # ---------------- Onglet Candidat ----------------
    with gr.Tab("Candidat"):
        with gr.Row(equal_height=False):
            with gr.Column(scale=5):
                gr.HTML(titre_section("file-text", "Votre CV (PDF, DOCX ou TXT)"), padding=False)
                cv_candidat = gr.File(label="Votre CV (PDF)", show_label=False, file_types=FORMATS_CV,
                                      type="filepath", elem_id="cv-candidat")
                gr.HTML(titre_section("briefcase", "Offre d'emploi"), padding=False)
                offre_candidat = gr.Textbox(label="Offre d'emploi", show_label=False, lines=12,
                                            placeholder="Collez ici le texte complet de l'offre...",
                                            elem_id="offre-candidat")
                # L'icône du bouton est ajoutée en CSS (un bouton Gradio n'accepte que du texte)
                bouton_analyser = gr.Button("Analyser", variant="primary", size="lg",
                                            elem_classes="bouton-principal", elem_id="bouton-analyser")
                info_candidat = gr.Markdown(estimer_candidat(None, ""), elem_classes="info-appels", container=False)
            with gr.Column(scale=6):
                score_html = gr.HTML(HTML_COMMENT_CA_MARCHE, padding=False)
                competences_html = gr.HTML("", padding=False)
                feedback_md = gr.Markdown(visible=False, elem_classes=["carte", "carte-texte"], elem_id="feedback",
                                          container=False)

        gr.Examples(
            examples=[[CV_DS, OFFRE_DS], [CV_WEB, OFFRE_WEB], [CV_WEB, OFFRE_DS]],
            inputs=[cv_candidat, offre_candidat],
            label="Exemples de démonstration",
        )

        # Événements : estimation des appels à chaque changement, analyse au clic
        cv_candidat.change(estimer_candidat, [cv_candidat, offre_candidat], info_candidat)
        offre_candidat.change(estimer_candidat, [cv_candidat, offre_candidat], info_candidat)
        bouton_analyser.click(analyser_candidat, [cv_candidat, offre_candidat],
                              [score_html, competences_html, feedback_md]
                              ).then(estimer_candidat, [cv_candidat, offre_candidat], info_candidat)

    # ---------------- Onglet Recruteur ----------------
    with gr.Tab("Recruteur"):
        analyses_etat = gr.State({})  # résultats du classement, gardés pour la synthèse

        with gr.Row(equal_height=False):
            with gr.Column():
                gr.HTML(titre_section("briefcase", "Offre d'emploi"), padding=False)
                offre_recruteur = gr.Textbox(label="Offre d'emploi", show_label=False, lines=10,
                                             placeholder="Collez ici le texte complet de l'offre...",
                                             elem_id="offre-recruteur")
            with gr.Column():
                gr.HTML(titre_section("users", "CV des candidats (PDF, DOCX ou TXT)"), padding=False)
                cvs_recruteur = gr.File(label="CV des candidats", show_label=False, file_types=FORMATS_CV,
                                        file_count="multiple", type="filepath", elem_id="cvs-recruteur")
        bouton_classer = gr.Button("Classer les candidats", variant="primary", size="lg",
                                   elem_classes="bouton-principal", elem_id="bouton-classer")
        info_classement = gr.Markdown(estimer_classement("", None), elem_classes="info-appels", container=False)

        gr.Examples(
            examples=[[OFFRE_DS, CVS_DEMO], [OFFRE_WEB, CVS_DEMO]],
            inputs=[offre_recruteur, cvs_recruteur],
            label="Exemples de démonstration",
        )

        tableau =gr.HTML(HTML_CLASSEMENT_VIDE, padding=False, elem_id="tableau")

        gr.HTML(titre_section("clipboard-list", "Synthèse du candidat"), padding=False)
        with gr.Row(equal_height=True):
            choix_cv = gr.Dropdown(label="Candidat à synthétiser", show_label=False, choices=[], scale=3)
            bouton_synthese = gr.Button("Générer la synthèse", variant="secondary", scale=1,
                                        elem_id="bouton-synthese")
        info_synthese = gr.Markdown(estimer_synthese(None, {}), elem_classes="info-appels", container=False)
        synthese_md = gr.Markdown(visible=False, elem_classes=["carte", "carte-texte"], elem_id="synthese",
                                  container=False)

        offre_recruteur.change(estimer_classement, [offre_recruteur, cvs_recruteur], info_classement)
        cvs_recruteur.change(estimer_classement, [offre_recruteur, cvs_recruteur], info_classement)
        bouton_classer.click(classer_cvs, [offre_recruteur, cvs_recruteur],
                             [tableau, analyses_etat, choix_cv]
                             ).then(estimer_classement, [offre_recruteur, cvs_recruteur], info_classement)
        choix_cv.change(estimer_synthese, [choix_cv, analyses_etat], info_synthese)
        bouton_synthese.click(synthese_selection, [choix_cv, analyses_etat], synthese_md
                              ).then(estimer_synthese, [choix_cv, analyses_etat], info_synthese)

    gr.HTML(HTML_PIED, padding=False)


if __name__ == "__main__":
    # Gradio 6 : le thème et le CSS se passent à launch() (et non plus à gr.Blocks).
    # head = ajouté dans <head> de la page : les images des icônes de boutons (variables CSS).
    # footer_links=[] : retire le pied de page de Gradio (liens API / Gradio / paramètres).
    demo.launch(theme=THEME, css_paths=[DOSSIER_ASSETS / "style.css"], head=variables_icones_boutons(),
                footer_links=[])
