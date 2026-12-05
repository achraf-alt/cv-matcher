# matching.py — Comparaison CV / offre : profils structurés, exigences, score explicable sur 100.
# Ce module n'appelle PAS le LLM : le score est entièrement calculé en Python (le LLM ne peut pas le modifier).

from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from synonymes import canonique, cle, normaliser_langues, present_dans_texte

# ======================================================================
# Constantes (réglées sur le jeu de CALIBRAGE uniquement : voir resultats/calibration.md)
# ======================================================================

# Poids des 4 parties du score final (total = 1). Une partie impossible à évaluer (ex. aucune langue
# demandée) est retirée et les poids des autres parties sont recalculés pour faire 1.
POIDS = {
    "competences": 0.50,   # couverture des compétences requises (x2) et souhaitées (x1) : partie principale
    "profil": 0.20,        # similarité sémantique des profils structurés (embeddings e5)
    "experience": 0.20,    # années d'expérience / niveau par rapport au minimum demandé
    "langues": 0.10,       # langues demandées présentes dans le CV
}

# Exigence <-> compétence du CV (comparaison symétrique, préfixe "query: " des deux côtés)
SEUIL_PRESENTE = 0.95      # au-dessus : compétence présente
SEUIL_PROCHE = 0.91        # entre les deux : compétence proche
# Exigence <-> phrase d'une expérience ou d'un projet (embeddings) : seulement "proche".
# Calibrage : de fausses correspondances montent à 0.912 ("Tests automatisés" ~ "Automatisation de rapports Excel"),
# au-dessus de la meilleure vraie (0.903) -> seuil placé au-dessus : cette voie est quasi désactivée.
# Une expérience ou un projet compte surtout via la recherche de mots-clés / synonymes (comparer_exigences, étape 2).
SEUIL_PROCHE_PHRASE = 0.92

# Similarité des profils : bonnes paires médiane 0.852, mauvaises paires médiane 0.812 (calibrage) -> 0-100
SIM_MIN = 0.80
SIM_MAX = 0.92

# Plafond du score final selon la couverture des compétences REQUISES (0 à 1, présente = 1, proche = 0,5) :
# plafond = PLAFOND_BASE + PLAFOND_PENTE x couverture  ->  0 % couvert : 10/100 ; 30 % : 40/100 ; >= 90 % : pas de plafond.
# Sans plafond, un CV sans aucune compétence requise obtenait ~30/100 grâce aux parties expérience et langues.
PLAFOND_BASE = 10
PLAFOND_PENTE = 100

POIDS_REQUISE = 2
POIDS_SOUHAITEE = 1
VALEUR_STATUT = {"présente": 1, "proche": 0.5, "manquante": 0}
RANG_NIVEAU = {"stage": 0, "étudiant": 0, "junior": 1, "confirmé": 2, "senior": 3}

# Chargement du modèle d'embeddings UNE seule fois (au chargement du module)
print("Chargement du modèle d'embeddings...")
modele = SentenceTransformer("intfloat/multilingual-e5-base")


def encoder(textes):
    """Transforme une liste de textes en vecteurs (embeddings) de longueur 1."""
    return modele.encode(textes, normalize_embeddings=True)


# ======================================================================
# Profils structurés (courts : e5 ne lit que les 512 premiers tokens)
# ======================================================================

def profil_cv(infos):
    """Titre + compétences + expériences + projets : l'essentiel du CV, sans le "bruit" du texte brut."""
    morceaux = [infos.titre, "Compétences : " + ", ".join(infos.competences)]
    morceaux += [f"{e.poste} : {e.description}" for e in infos.experiences]
    morceaux += [f"Projet {p.titre} : {p.description}" for p in infos.projets]
    return ". ".join(m for m in morceaux if m.strip(" :"))


def profil_offre(infos):
    """Titre + missions + compétences demandées."""
    morceaux = [infos.titre, "Missions : " + " ; ".join(infos.missions),
                "Compétences : " + ", ".join(infos.competences_requises + infos.competences_souhaitees)]
    return ". ".join(m for m in morceaux if m.strip(" :"))


def phrases_cv(infos):
    """Phrases courtes des expériences et des projets, où une exigence peut être satisfaite indirectement
    (ex. "fine-tune language models" satisfait par un projet de fine-tuning)."""
    phrases = []
    # Les intitulés de poste seuls ("Développeur", "Data Analyst") sont exclus : trop vagues, ils créaient
    # de fausses correspondances lors du calibrage.
    for texte in ([e.description for e in infos.experiences]
                  + [p.titre for p in infos.projets] + [p.description for p in infos.projets]):
        for morceau in texte.replace(";", "\n").replace(". ", "\n").splitlines():
            morceau = morceau.strip(" -•.")
            if len(morceau) >= 8:
                phrases.append(morceau)
    return list(dict.fromkeys(phrases))


def similarite_profils(infos_cv, infos_offre):
    """Similarité cosinus entre le profil de l'offre ("query: ") et celui du CV ("passage: ")."""
    emb_offre = encoder(["query: " + profil_offre(infos_offre)])
    emb_cv = encoder(["passage: " + profil_cv(infos_cv)])
    return float(cosine_similarity(emb_offre, emb_cv)[0][0])


# ======================================================================
# Exigences de l'offre
# ======================================================================

def comparer_exigences(infos_cv, exigences):
    """Pour chaque exigence : présente / proche / manquante, avec la meilleure correspondance et sa source.
    Ordre : 1) même nom canonique qu'une compétence du CV ; 2) mot présent dans une expérience/un projet ;
    3) similarité d'embeddings avec les compétences (présente/proche) ou les phrases (proche seulement)."""
    if not exigences:
        return []
    competences = infos_cv.competences + infos_cv.soft_skills
    phrases = phrases_cv(infos_cv)
    par_cle = {cle(canonique(c)): c for c in competences}
    candidats = [("compétence", c) for c in competences] + [("expérience", p) for p in phrases]
    matrice = None
    if candidats:
        matrice = cosine_similarity(encoder(["query: " + e for e in exigences]),
                                    encoder(["query: " + texte for _, texte in candidats]))

    resultats = []
    for i, exigence in enumerate(exigences):
        r = {"competence": exigence, "correspondance": "", "score": 0.0, "statut": "manquante", "source": ""}
        k = cle(canonique(exigence))
        phrase = next((p for p in phrases if present_dans_texte(exigence, cle(p))), None)
        if k in par_cle:
            r.update(correspondance=par_cle[k], score=1.0, statut="présente", source="compétence")
        elif phrase:
            r.update(correspondance=phrase, score=1.0, statut="présente", source="expérience")
        elif matrice is not None:
            j = int(matrice[i].argmax())
            source, texte = candidats[j]
            score = float(matrice[i][j])
            r.update(correspondance=texte, score=round(score, 3), source=source)
            if source == "compétence" and score >= SEUIL_PRESENTE:
                r["statut"] = "présente"
            elif score >= (SEUIL_PROCHE if source == "compétence" else SEUIL_PROCHE_PHRASE):
                r["statut"] = "proche"
        resultats.append(r)
    return resultats


# ======================================================================
# Les 4 parties du score
# ======================================================================

def score_competences(requises, souhaitees):
    """Couverture pondérée : requises x2, souhaitées x1 ; présente = 1, proche = 0,5. None si rien à évaluer."""
    points = (sum(POIDS_REQUISE * VALEUR_STATUT[r["statut"]] for r in requises)
              + sum(POIDS_SOUHAITEE * VALEUR_STATUT[r["statut"]] for r in souhaitees))
    maximum = POIDS_REQUISE * len(requises) + POIDS_SOUHAITEE * len(souhaitees)
    return (points / maximum, f"{sum(r['statut'] == 'présente' for r in requises + souhaitees)} présente(s) "
                              f"sur {len(requises + souhaitees)} exigence(s)") if maximum else (None, "aucune exigence")


def score_profil(sim):
    """Similarité brute ramenée sur 0-1 entre SIM_MIN et SIM_MAX."""
    return min(max((sim - SIM_MIN) / (SIM_MAX - SIM_MIN), 0), 1), f"similarité {sim:.3f}"


def score_experience(infos_cv, infos_offre):
    """Années du CV / minimum demandé (plafonné à 1). Sans minimum, comparaison des niveaux. None si rien n'est demandé."""
    if getattr(infos_cv, "plan_b", ""):   # CV lu sans LLM : pas de dates fiables -> partie retirée du calcul
        return None, "non évaluée (analyse simplifiée)"
    annees, minimum = infos_cv.annees_experience_total, infos_offre.annees_experience_min
    if minimum is not None:
        if minimum <= 0:
            return 1.0, "débutant accepté"
        return min(annees / minimum, 1.0), f"{annees:g} an(s) pour {minimum:g} demandé(s)"
    requis = RANG_NIVEAU.get(infos_offre.niveau_requis)
    if requis is None:
        return None, "non précisée dans l'offre"
    ecart = requis - RANG_NIVEAU.get(infos_cv.niveau, 0)
    return (1.0 if ecart <= 0 else 0.5 if ecart == 1 else 0.0), f"niveau {infos_cv.niveau} pour {infos_offre.niveau_requis} demandé"


def score_langues(infos_cv, infos_offre):
    """Part des langues demandées présentes dans le CV. None si l'offre n'en demande aucune."""
    demandees = normaliser_langues(infos_offre.langues)
    if not demandees:
        return None, "aucune langue demandée"
    du_cv = normaliser_langues(infos_cv.langues)
    manquantes = [l for l in demandees if l not in du_cv]
    return (len(demandees) - len(manquantes)) / len(demandees), \
        ("toutes présentes" if not manquantes else "manquante(s) : " + ", ".join(manquantes))


def couverture_requises(requises, souhaitees):
    """Part des compétences requises couvertes (présente = 1, proche = 0,5), entre 0 et 1.
    Sans compétence requise, on prend les souhaitées ; sans aucune exigence : None (pas de plafond)."""
    exigences = requises or souhaitees
    if not exigences:
        return None
    return sum(VALEUR_STATUT[r["statut"]] for r in exigences) / len(exigences)


def calculer_score(infos_cv, infos_offre):
    """Score final sur 100 = moyenne pondérée des 4 parties (voir POIDS), plafonnée selon la couverture
    des compétences requises (voir PLAFOND_BASE), avec le détail de chaque partie."""
    exigences_depuis_missions = not (infos_offre.competences_requises or infos_offre.competences_souhaitees)
    requises = comparer_exigences(infos_cv, infos_offre.competences_requises
                                  or (infos_offre.missions if exigences_depuis_missions else []))
    souhaitees = comparer_exigences(infos_cv, infos_offre.competences_souhaitees)
    sim = similarite_profils(infos_cv, infos_offre)

    calculs = {
        "competences": score_competences(requises, souhaitees),
        "profil": score_profil(sim),
        "experience": score_experience(infos_cv, infos_offre),
        "langues": score_langues(infos_cv, infos_offre),
    }
    evaluees = {nom: valeur for nom, (valeur, _) in calculs.items() if valeur is not None}
    poids_total = sum(POIDS[nom] for nom in evaluees)
    score_brut = sum(POIDS[nom] * valeur for nom, valeur in evaluees.items()) / poids_total * 100

    # Plafond : l'expérience et les langues ne peuvent pas compenser l'absence des compétences demandées
    couverture = couverture_requises(requises, souhaitees)
    plafond = None if couverture is None else min(PLAFOND_BASE + PLAFOND_PENTE * couverture, 100)
    score_final = score_brut if plafond is None else min(score_brut, plafond)

    parties = {nom: {"score": None if valeur is None else round(valeur * 100, 1),
                     "poids": POIDS[nom], "poids_effectif": round(POIDS[nom] / poids_total, 3) if valeur is not None else 0,
                     "detail": detail}
               for nom, (valeur, detail) in calculs.items()}
    toutes = requises + souhaitees
    return {
        "score_final": round(score_final, 1),
        "score_brut": round(score_brut, 1),                       # avant plafond
        "couverture_requises": None if couverture is None else round(couverture * 100, 1),
        "plafond": None if plafond is None else round(plafond, 1),
        "plafond_applique": plafond is not None and score_brut > plafond,
        "parties": parties,
        "similarite_globale": round(sim, 3),
        "score_global": parties["profil"]["score"],             # noms conservés pour l'interface
        "score_competences": parties["competences"]["score"],
        "presentes": [r["competence"] for r in toutes if r["statut"] == "présente"],
        "proches": [r["competence"] for r in toutes if r["statut"] == "proche"],
        "manquantes": [r["competence"] for r in toutes if r["statut"] == "manquante"],
        "manquantes_requises": [r["competence"] for r in requises if r["statut"] == "manquante"],
        "manquantes_souhaitees": [r["competence"] for r in souhaitees if r["statut"] == "manquante"],
        "detail_requises": requises,
        "detail_souhaitees": souhaitees,
        "exigences_depuis_missions": exigences_depuis_missions,
    }


def score_tfidf(texte_cv, texte_offre):
    """Baseline : similarité cosinus entre les vecteurs TF-IDF des deux textes bruts (sur 100)."""
    vectoriseur = TfidfVectorizer()
    matrice = vectoriseur.fit_transform([texte_cv, texte_offre])
    return round(float(cosine_similarity(matrice[0], matrice[1])[0][0]) * 100, 1)
