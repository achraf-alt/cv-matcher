# matching.py — Comparaison CV / offre : embeddings, similarité cosinus, score /100 et baseline TF-IDF.
# Ce module n'appelle PAS le LLM.

from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- Seuils de similarité entre deux compétences (calibrés : voir resultats/calibration.md) ---
SEUIL_PRESENTE = 0.95  # au-dessus : la compétence est considérée présente dans le CV
SEUIL_PROCHE = 0.91    # entre les deux seuils : compétence proche ; en dessous : manquante

# --- Similarité globale : e5 donne rarement moins de 0.80, même pour des textes sans rapport.
# On ramène donc l'intervalle [SIM_MIN, SIM_MAX] vers [0, 100] pour que le score soit parlant.
SIM_MIN = 0.80
SIM_MAX = 0.90

# --- Poids des compétences dans la couverture ---
POIDS_REQUISE = 2
POIDS_SOUHAITEE = 1
VALEUR_STATUT = {"présente": 1, "proche": 0.5, "manquante": 0}

# Chargement du modèle d'embeddings UNE seule fois (au chargement du module)
print("Chargement du modèle d'embeddings...")
modele = SentenceTransformer("intfloat/multilingual-e5-base")


def encoder(textes):
    """Transforme une liste de textes en vecteurs (embeddings) de longueur 1."""
    return modele.encode(textes, normalize_embeddings=True)


def similarite_globale(texte_cv, texte_offre):
    """Similarité cosinus entre le CV entier et l'offre entière (entre -1 et 1)."""
    emb_offre = encoder(["query: " + texte_offre])  # l'offre joue le rôle de la "question"
    emb_cv = encoder(["passage: " + texte_cv])      # le CV joue le rôle du "document"
    return float(cosine_similarity(emb_offre, emb_cv)[0][0])


def comparer_competences(competences_cv, competences_offre):
    """Pour chaque compétence de l'offre, trouve la compétence du CV la plus proche et la classe."""
    if not competences_offre:
        return []
    if not competences_cv:
        return [{"competence": c, "correspondance": "", "score": 0.0, "statut": "manquante"}
                for c in competences_offre]

    # Compétence contre compétence = comparaison symétrique : préfixe "query: " des deux côtés
    emb_offre = encoder(["query: " + c for c in competences_offre])
    emb_cv = encoder(["query: " + c for c in competences_cv])
    matrice = cosine_similarity(emb_offre, emb_cv)  # lignes = offre, colonnes = CV

    resultats = []
    for i, competence in enumerate(competences_offre):
        j = matrice[i].argmax()  # position de la compétence du CV la plus proche
        score = float(matrice[i][j])
        if score >= SEUIL_PRESENTE:
            statut = "présente"
        elif score >= SEUIL_PROCHE:
            statut = "proche"
        else:
            statut = "manquante"
        resultats.append({"competence": competence, "correspondance": competences_cv[j],
                          "score": round(score, 3), "statut": statut})
    return resultats


def calculer_score(infos_cv, infos_offre, texte_cv, texte_offre):
    """Score final /100 = 50 % similarité globale + 50 % couverture des compétences."""
    # Partie 1 : similarité globale, ramenée sur 0-100
    sim = similarite_globale(texte_cv, texte_offre)
    score_global = min(max((sim - SIM_MIN) / (SIM_MAX - SIM_MIN), 0), 1) * 100

    # Partie 2 : couverture des compétences (les requises comptent double)
    requises = comparer_competences(infos_cv.competences, infos_offre.competences_requises)
    souhaitees = comparer_competences(infos_cv.competences, infos_offre.competences_souhaitees)
    points = (sum(POIDS_REQUISE * VALEUR_STATUT[r["statut"]] for r in requises)
              + sum(POIDS_SOUHAITEE * VALEUR_STATUT[r["statut"]] for r in souhaitees))
    points_max = POIDS_REQUISE * len(requises) + POIDS_SOUHAITEE * len(souhaitees)

    if points_max > 0:
        score_competences = points / points_max * 100
        score_final = 0.5 * score_global + 0.5 * score_competences
    else:  # l'offre ne cite aucune compétence : on garde seulement la similarité globale
        score_competences = None
        score_final = score_global

    toutes = requises + souhaitees
    return {
        "score_final": round(score_final, 1),
        "similarite_globale": round(sim, 3),
        "score_global": round(score_global, 1),
        "score_competences": None if score_competences is None else round(score_competences, 1),
        "presentes": [r["competence"] for r in toutes if r["statut"] == "présente"],
        "proches": [r["competence"] for r in toutes if r["statut"] == "proche"],
        "manquantes": [r["competence"] for r in toutes if r["statut"] == "manquante"],
        "manquantes_requises": [r["competence"] for r in requises if r["statut"] == "manquante"],
        "manquantes_souhaitees": [r["competence"] for r in souhaitees if r["statut"] == "manquante"],
        "detail_requises": requises,
        "detail_souhaitees": souhaitees,
    }


def score_tfidf(texte_cv, texte_offre):
    """Baseline : similarité cosinus entre les vecteurs TF-IDF des deux textes (sur 100)."""
    vectoriseur = TfidfVectorizer()
    matrice = vectoriseur.fit_transform([texte_cv, texte_offre])
    return round(float(cosine_similarity(matrice[0], matrice[1])[0][0]) * 100, 1)


# Test : tous les CV face à toutes les offres, à partir du cache (aucun appel LLM)
if __name__ == "__main__":
    from pathlib import Path

    from extract import extraire_texte_pdf
    from llm import extraire_infos_cv, extraire_infos_offre, nom_cache_cv

    # Les extractions sont lues depuis data/cache/ (le LLM n'est appelé que si un document est nouveau)
    cvs = []
    for pdf in sorted(Path("data/cvs").glob("*.pdf")):
        texte = extraire_texte_pdf(pdf)
        infos = extraire_infos_cv(texte, nom_cache_cv(pdf.name, texte))
        cvs.append((pdf.stem, infos, texte))

    offres = []
    for txt in sorted(Path("data/offres").glob("*.txt")):
        texte = txt.read_text(encoding="utf-8")
        offres.append((txt.stem, extraire_infos_offre(texte, txt.name), texte))

    tableau = []
    for nom_cv, infos_cv, texte_cv in cvs:
        for nom_offre, infos_offre, texte_offre in offres:
            res = calculer_score(infos_cv, infos_offre, texte_cv, texte_offre)
            tfidf = score_tfidf(texte_cv, texte_offre)
            tableau.append((nom_cv, nom_offre, res, tfidf))

            # Détail compétence par compétence (pour calibrer les seuils)
            print(f"\n=== {nom_cv}  x  {nom_offre} ===")
            print(f"Similarité globale brute : {res['similarite_globale']}  ->  {res['score_global']}/100")
            for titre, detail in [("Requises", res["detail_requises"]), ("Souhaitées", res["detail_souhaitees"])]:
                print(f"  {titre} :")
                for r in detail:
                    print(f"    {r['score']:.3f}  {r['statut']:<10} {r['competence']:<18} ~ {r['correspondance']}")

    print("\n" + "=" * 110)
    print(f"{'CV':<30}{'Offre':<32}{'Sémantique':>11}{'TF-IDF':>8}   Compétences manquantes")
    print("=" * 110)
    for nom_cv, nom_offre, res, tfidf in tableau:
        print(f"{nom_cv:<30}{nom_offre:<32}{res['score_final']:>11}{tfidf:>8}   {', '.join(res['manquantes'])}")
