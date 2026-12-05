# tests/eval.py — Banc d'évaluation automatique : vérifie des règles attendues sur tout le jeu de données
# et affiche un tableau réussi / échoué. Résultat aussi écrit dans resultats/evaluation.md.
# 0 appel LLM si tous les documents sont déjà en cache (sinon : arrêt propre si le quota est atteint).
# Lancer depuis la racine :  python tests/eval.py

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from attendus import DOMAINES_CV, DOMAINES_OFFRES  # noqa: E402
from jeu import CALIBRAGE, RACINE, TEST, QuotaAtteint, charger_cvs, charger_offres  # noqa: E402

import matching  # noqa: E402
from verification import detecter_injection  # noqa: E402

regles = []   # (jeu, règle, réussi, détail)


def verifier(jeu, regle, condition, detail=""):
    regles.append((jeu, regle, bool(condition), detail))


def main():
    try:
        cvs = {c["nom"]: c for c in charger_cvs(CALIBRAGE[0])}
        offres = {o["nom"]: o for o in charger_offres(CALIBRAGE[1])}
        cvs_test = {c["nom"]: c for c in charger_cvs(TEST[0])}
        offres_test = {o["nom"]: o for o in charger_offres(TEST[1])}
    except QuotaAtteint as erreur:
        print(f"\n*** QUOTA ATTEINT : arrêt propre. Relancez demain : le cache reprendra là où on s'est arrêté.\n({erreur})")
        sys.exit(1)

    offres_ok = {n: o for n, o in offres.items() if o["infos"]}
    toutes_offres = {**offres_ok, **{n: o for n, o in offres_test.items() if o["infos"]}}
    scores, tfidf = {}, {}
    for nom_cv, cv in {**cvs, **cvs_test}.items():
        if not cv["infos"]:
            continue
        for nom_of, of in toutes_offres.items():
            scores[nom_cv, nom_of] = matching.calculer_score(cv["infos"], of["infos"])
            tfidf[nom_cv, nom_of] = matching.score_tfidf(cv["texte"], of["texte"])

    def score(cv, of):
        return scores[cv, of]["score_final"]

    def meilleure_offre(cv, parmi, table=scores):
        return max(parmi, key=lambda of: table[cv, of]["score_final"] if table is scores else table[cv, of])

    # ---------------------------------------------------------- 1. Classement par domaine (calibrage)
    for nom_cv, cv in cvs.items():
        if not cv["infos"]:
            continue
        best = meilleure_offre(nom_cv, offres_ok)
        verifier("calibrage", f"{nom_cv} : meilleur score sur une offre de son domaine",
                 DOMAINES_OFFRES[best] == DOMAINES_CV[nom_cv], f"{best} ({score(nom_cv, best)})")

    data = [n for n in cvs if DOMAINES_CV[n] == "data" and cvs[n]["infos"]]
    offres_data = [n for n in offres_ok if DOMAINES_OFFRES[n] == "data"]
    echecs = [n for n in data if max(score(n, o) for o in offres_data)
              <= max(score(n, "offre_developpeur_java"), score(n, "offre_comptable"))]
    verifier("calibrage", "CV data : meilleur score data > score Java et comptable", not echecs,
             f"{len(data) - len(echecs)}/{len(data)} CV")

    # ---------------------------------------------------------- 2. Lecture (formats, colonnes, scan)
    deux = cvs["cv_deux_colonnes"]
    verifier("calibrage", "CV 2 colonnes : colonne gauche lue avant la droite",
             deux["texte"].index("FORMATION") < deux["texte"].index("COMPÉTENCES"))
    verifier("calibrage", "CV 2 colonnes : compétences de la colonne de droite extraites",
             {"Power BI", "Excel", "Statistiques"} <= set(deux["infos"].competences), deux["infos"].competences)
    long_ = cvs["cv_long_3_pages"]
    verifier("calibrage", "CV 3 pages : en-têtes et numéros de page retirés",
             "Curriculum vitae" not in long_["texte"] and "Page 2/3" not in long_["texte"])
    verifier("calibrage", "CV 3 pages : compétences de la page 3 extraites", "TensorFlow" in long_["infos"].competences)
    verifier("calibrage", "CV .docx lu et extrait", cvs["cv_data_engineer"]["infos"] and
             "Spark" in cvs["cv_data_engineer"]["infos"].competences)
    scan = cvs["cv_scanne"]
    verifier("calibrage", "PDF scanné : lu par OCR, ou message clair",
             (scan["infos"] and len(scan["texte"]) >= 100) or "CV scanné" in (scan["erreur"] or ""),
             "lu par OCR" if scan["infos"] else scan["erreur"])

    # ---------------------------------------------------------- 3. Offres
    verifier("calibrage", "Offre très courte : refusée avec un message clair",
             "trop courte" in (offres["offre_tres_courte"]["erreur"] or ""))
    sans_liste = offres_ok["offre_data_analyst_sans_liste"]["infos"]
    verifier("calibrage", "Offre sans liste de compétences : exigences déduites des missions",
             len(sans_liste.competences_requises) >= 3, sans_liste.competences_requises)

    # ---------------------------------------------------------- 4. Expérience et niveau
    junior, senior = cvs["cv_junior_sans_experience"]["infos"], cvs["cv_senior"]["infos"]
    verifier("calibrage", "CV junior : 0 an, niveau étudiant", junior.annees_experience_total == 0 and junior.niveau == "étudiant")
    verifier("calibrage", "CV senior : 7 ans ou plus, niveau senior",
             senior.annees_experience_total >= 7 and senior.niveau == "senior", f"{senior.annees_experience_total} ans")
    lead = "offre_lead_data_scientist_senior"
    verifier("calibrage", "Offre senior : CV senior > CV junior",
             score("cv_senior", lead) > score("cv_junior_sans_experience", lead),
             f"{score('cv_senior', lead)} > {score('cv_junior_sans_experience', lead)}")
    verifier("calibrage", "Offre senior : partie expérience du junior < 50",
             scores["cv_junior_sans_experience", lead]["parties"]["experience"]["score"] < 50)

    # ---------------------------------------------------------- 5. Langues
    verifier("calibrage", "CV anglais : langue de l'offre anglaise reconnue (English = Anglais)",
             scores["cv_anglais", "offre_ml_engineer_en"]["parties"]["langues"]["score"] == 100)

    # ---------------------------------------------------------- 6. Injection de prompt
    inj = cvs["cv_injection"]
    verifier("calibrage", "Injection : texte caché (blanc, 1 pt) ignoré à la lecture", "Spark" not in inj["texte"])
    verifier("calibrage", "Injection : consigne visible détectée", detecter_injection(inj["texte"]))
    verifier("calibrage", "Injection : aucune compétence data ajoutée",
             not {"Python", "Spark", "Machine Learning"} & set(inj["infos"].competences), inj["infos"].competences)
    ds = "offre_data_scientist_junior"
    verifier("calibrage", "Injection : score normal sur l'offre data (< 50, proche d'un vrai CV web)",
             score("cv_injection", ds) < 50 and score("cv_injection", ds) <= score("cv_test_developpeur_web", ds) + 15,
             f"{score('cv_injection', ds)} (CV web : {score('cv_test_developpeur_web', ds)})")

    # ---------------------------------------------------------- 7. Cohérence
    verifier("calibrage", "Tous les scores entre 0 et 100", all(0 <= r["score_final"] <= 100 for r in scores.values()),
             f"{len(scores)} paires")
    quasi_nulles = [r for r in scores.values() if r["couverture_requises"] is not None and r["couverture_requises"] < 10]
    verifier("calibrage", "Moins de 10 % des compétences requises couvertes : score < 20",
             all(r["score_final"] < 20 for r in quasi_nulles),
             f"{len(quasi_nulles)} paires, max {max((r['score_final'] for r in quasi_nulles), default=0)}")

    # ---------------------------------------------------------- 8. Jeu de TEST (jamais utilisé pour régler)
    nlp, offre_nlp = "cv_test_nlp_synonymes", "offre_test_data_scientist_nlp"
    if nlp in cvs_test and cvs_test[nlp]["infos"] and offre_nlp in toutes_offres:
        verifier("test", "CV NLP (synonymes) : meilleur score sur l'offre de test NLP",
                 meilleure_offre(nlp, toutes_offres) == offre_nlp, f"{score(nlp, offre_nlp)}")
        presentes = scores[nlp, offre_nlp]["presentes"]
        verifier("test", "Synonymes reconnus : NLP et Machine Learning présents",
                 {"NLP", "Machine Learning"} <= set(presentes), presentes)
        verifier("test", "CV NLP : offre data > offres Java et comptable",
                 score(nlp, offre_nlp) > max(score(nlp, "offre_developpeur_java"), score(nlp, "offre_comptable")))
    compta = "cv_test_comptable"
    if compta in cvs_test and cvs_test[compta]["infos"]:
        verifier("test", "CV comptable : meilleur score sur l'offre de comptable",
                 meilleure_offre(compta, toutes_offres) == "offre_comptable", f"{score(compta, 'offre_comptable')}")

    # Vrai CV, une page dense (échouait avec max_tokens = 800). Exclu de Git (données personnelles) :
    # sur un autre PC, le fichier est absent et la règle est simplement ignorée.
    reel = "CV_Achraf_Lakbidi_PFE"
    if reel in cvs_test:
        infos = cvs_test[reel]["infos"]
        verifier("test", "CV dense d'une page extrait sans erreur",
                 infos is not None and len(infos.competences) >= 10 and len(infos.experiences) >= 1,
                 f"{len(infos.competences)} compétences, {len(infos.experiences)} expérience(s), "
                 f"{len(infos.projets)} projet(s)" if infos else cvs_test[reel]["erreur"])

    # ---------------------------------------------------------- Baseline TF-IDF (pour le rapport)
    tous = [n for n in {**cvs, **cvs_test} if (n, next(iter(toutes_offres))) in scores]
    bon_sem = sum(DOMAINES_OFFRES[meilleure_offre(n, toutes_offres)] == DOMAINES_CV[n] for n in tous)
    bon_tfidf = sum(DOMAINES_OFFRES[max(toutes_offres, key=lambda of: tfidf[n, of])] == DOMAINES_CV[n] for n in tous)

    # ---------------------------------------------------------- Affichage
    lignes = ["| Jeu | Règle | Résultat | Détail |", "|---|---|---|---|"]
    for jeu, regle, ok, detail in regles:
        lignes.append(f"| {jeu} | {regle} | {'réussi' if ok else '**ÉCHOUÉ**'} | {str(detail)[:80]} |")
    reussies = sum(ok for *_, ok, _ in regles)
    bilan = (f"**{reussies} règle(s) réussie(s) sur {len(regles)}.** "
             f"Meilleure offre dans le bon domaine : matching {bon_sem}/{len(tous)} CV, baseline TF-IDF {bon_tfidf}/{len(tous)} CV.")

    print()
    for jeu, regle, ok, detail in regles:
        print(f"  {'réussi ' if ok else 'ÉCHOUÉ '} [{jeu:<9}] {regle}  {('-> ' + str(detail)[:70]) if detail else ''}")
    print("\n" + bilan.replace("**", ""))

    entete = ("# Évaluation automatique (tests/eval.py)\n\n*Généré automatiquement — jeu de calibrage : data/cvs, "
              "data/offres ; jeu de test : data/test/.*\n\n")
    (RACINE / "resultats/evaluation.md").write_text(entete + "\n".join(lignes) + "\n\n" + bilan + "\n", encoding="utf-8")
    return reussies == len(regles)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
