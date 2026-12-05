# tests/test_pannes_llm.py — Pannes du LLM SIMULÉES (0 appel réel) : JSON coupé, texte vide, JSON mal formé,
# erreur 429, quota du jour, erreur réseau. L'application doit TOUJOURS renvoyer un résultat.
# Le client OpenAI est remplacé par un faux client qui renvoie des réponses préparées à l'avance.
import json
from html import unescape
from types import SimpleNamespace as NS

import httpx
import pytest
from openai import APIConnectionError, RateLimitError

import llm

URL = "https://openrouter.ai/api/v1/chat/completions"
JSON_CV = json.dumps({
    "nom": "Sara Test", "titre": "Data Scientist", "competences": ["Python", "SQL"], "soft_skills": [],
    "experiences": [{"poste": "Stagiaire data", "entreprise": "Fictive", "date_debut": "Janvier 2024",
                     "date_fin": "Juin 2024", "duree": "6 mois", "description": "Analyse de données avec Python"}],
    "projets": [], "formation": ["Master Data Science"], "langues": ["Français"]}, ensure_ascii=False)
TEXTE_CV = ("Sara Test\nData Scientist\nCompétences : Python, SQL, Docker\n"
            "Stagiaire data chez Fictive, janvier 2024 - juin 2024 (6 mois) : analyse de données avec Python\n"
            "Formation : Master Data Science\nLangues : Français, Anglais")
TEXTE_OFFRE = ("Data Scientist junior (offre fictive pour les tests de pannes simulées)\n"
               "Missions : construire des modèles et présenter les résultats aux équipes métier.\n"
               "Compétences requises : Python, SQL, Machine Learning\n"
               "Compétences souhaitées : Docker, Git\n"
               "Profil : 2 ans d'expérience minimum, français et anglais courants.")


# ---------------------------------------------------------------- fausses réponses
def reponse(texte, fin="stop"):
    """Réponse non streamée, avec finish_reason et usage comme celles d'OpenRouter."""
    usage = NS(model_dump=lambda: {"prompt_tokens": 900, "completion_tokens": 120})
    return NS(choices=[NS(message=NS(content=texte), finish_reason=fin)], model="faux-modele", usage=usage)


def flux(*morceaux, erreur=None):
    """Réponse streamée : quelques morceaux de texte, puis éventuellement une coupure (erreur)."""
    def generateur():
        for m in morceaux:
            yield NS(choices=[NS(delta=NS(content=m))])
        if erreur:
            raise erreur
    return generateur()


def erreur_429(message="Rate limit exceeded"):
    return RateLimitError(message, response=httpx.Response(429, request=httpx.Request("POST", URL)), body=None)


def erreur_reseau():
    return APIConnectionError(request=httpx.Request("POST", URL))


@pytest.fixture
def faux_llm(monkeypatch, tmp_path):
    """Faux client. reponses["cv" | "offre" | "redaction"] = liste de réponses ou d'erreurs, jouées dans l'ordre ;
    la dernière est rejouée indéfiniment. Cache et journal vont dans un dossier temporaire."""
    reponses = {"cv": [reponse(JSON_CV)], "offre": [erreur_429()], "redaction": [flux("Feedback simulé.")]}
    appels = []

    def creation(model, messages, temperature, stream=False, **options):
        contenu = messages[1]["content"] if len(messages) > 1 else ""
        genre = "cv" if "<document_cv>" in contenu else "offre" if "<document_offre>" in contenu else "redaction"
        appels.append({"genre": genre, "model": model, **options})
        file = reponses[genre]
        suivante = file.pop(0) if len(file) > 1 else file[0]
        if isinstance(suivante, Exception):
            raise suivante
        if callable(suivante):            # flux : un nouveau générateur à chaque appel
            return suivante()
        return suivante

    monkeypatch.setattr(llm.client.chat.completions, "create", creation)
    monkeypatch.setattr(llm.time, "sleep", lambda secondes: None)
    monkeypatch.setattr(llm, "MODELE", "principal")
    monkeypatch.setattr(llm, "MODELES_SECOURS", ["secours"])
    monkeypatch.setattr(llm, "OPTIONS_REFUSEES", {})
    monkeypatch.setattr(llm, "DOSSIER_CACHE", tmp_path / "cache")
    monkeypatch.setattr(llm, "DOSSIER_LOGS", tmp_path / "logs")
    return NS(reponses=reponses, appels=appels, dossier=tmp_path)


def extraction_cv(faux):
    return llm.extraire_infos_cv(TEXTE_CV, "cv_test_pannes")


# ---------------------------------------------------------------- 1. Réponses coupées ou mal formées
def test_json_coupe_relance_avec_une_limite_plus_haute(faux_llm):
    faux_llm.reponses["cv"] = [reponse(JSON_CV[:80], fin="length"), reponse(JSON_CV)]
    infos = extraction_cv(faux_llm)
    assert not infos.plan_b and infos.nom == "Sara Test"
    assert [a["max_tokens"] for a in faux_llm.appels] == [llm.MAX_TOKENS_EXTRACTION, llm.MAX_TOKENS_EXTRACTION_RELANCE]
    assert (faux_llm.dossier / "cache" / "cv_test_pannes__v2.json").exists()


def test_json_coupe_deux_fois_repare_mais_pas_mis_en_cache(faux_llm):
    faux_llm.reponses["cv"] = [reponse(JSON_CV[:150], fin="length")]
    infos = extraction_cv(faux_llm)
    assert not infos.plan_b and infos.nom == "Sara Test"          # début du JSON récupéré par json-repair
    assert len(faux_llm.appels) == 2
    assert not (faux_llm.dossier / "cache" / "cv_test_pannes__v2.json").exists()


def test_json_mal_forme_repare_sans_nouvel_appel(faux_llm):
    abime = "Voici le JSON :\n```json\n" + JSON_CV.replace('"SQL"]', '"SQL",]').replace('"Sara Test"', "'Sara Test'") + "\n```"
    faux_llm.reponses["cv"] = [reponse(abime)]
    infos = extraction_cv(faux_llm)
    assert infos.nom == "Sara Test" and "SQL" in infos.competences
    assert len(faux_llm.appels) == 1


def test_champ_invalide_remplace_par_sa_valeur_par_defaut(faux_llm):
    donnees = json.loads(JSON_CV)
    donnees["nom"] = None                                         # null au lieu d'un texte
    donnees["experiences"].append("pas une expérience")           # élément de liste invalide
    faux_llm.reponses["cv"] = [reponse(json.dumps(donnees, ensure_ascii=False))]
    infos = extraction_cv(faux_llm)
    assert infos.nom == "" and len(infos.experiences) == 1 and "Python" in infos.competences


# ---------------------------------------------------------------- 2. Plan B (le LLM ne répond pas)
@pytest.mark.parametrize("panne, motif, nb_appels", [
    (reponse(""), "réponse mal formée", 2),                              # texte vide : 1 nouvel essai puis plan B
    (erreur_429(), "tous les modèles sont saturés", 6),                   # 3 essais x 2 modèles
    (erreur_429("free-models-per-day"), "quota gratuit du jour atteint", 1),
    (erreur_reseau(), "service injoignable", 1),                          # même serveur pour tous : pas de secours
])
def test_plan_b_sans_llm(faux_llm, panne, motif, nb_appels):
    faux_llm.reponses["cv"] = [panne]
    infos = extraction_cv(faux_llm)
    assert infos.plan_b == motif
    assert {"Python", "SQL", "Docker"} <= set(infos.competences)        # trouvées avec le dictionnaire
    assert set(infos.langues) == {"Français", "Anglais"}
    assert len(faux_llm.appels) == nb_appels
    assert not (faux_llm.dossier / "cache" / "cv_test_pannes__v2.json").exists()   # le LLM sera réessayé


def test_plan_b_offre_requises_souhaitees_et_annees(faux_llm):
    infos = llm.extraire_infos_offre(TEXTE_OFFRE, "offre_test_pannes")   # réponse "offre" = 429 partout
    assert infos.plan_b
    assert infos.competences_requises == ["Machine Learning", "Python", "SQL"]
    assert infos.competences_souhaitees == ["Docker", "Git"]
    assert infos.annees_experience_min == 2


def test_journal_des_extractions(faux_llm):
    faux_llm.reponses["cv"] = [reponse(JSON_CV[:80], fin="length"), reponse(JSON_CV)]
    extraction_cv(faux_llm)
    faux_llm.reponses["cv"] = [erreur_429()]
    llm.extraire_infos_cv(TEXTE_CV + " (variante)", "cv_test_pannes_2")
    lignes = [json.loads(l) for l in (faux_llm.dossier / "logs" / "extractions.jsonl").read_text("utf-8").splitlines()]
    extractions = [l for l in lignes if l["evenement"] == "extraction"]
    assert [l["finish_reason"] for l in extractions] == ["length", "stop"]
    assert extractions[0]["usage"]["completion_tokens"] == 120 and extractions[0]["reponse_brute"] == JSON_CV[:80]
    assert lignes[-1]["evenement"] == "plan_b" and lignes[-1]["motif"] == "tous les modèles sont saturés"


# ---------------------------------------------------------------- 3. Rédaction (feedback, synthèse)
RESULTAT = {"score_final": 42.0, "score_brut": 42.0, "plafond": None, "plafond_applique": False,
            "couverture_requises": 33.3, "parties": {}, "presentes": ["Python"], "proches": [],
            "manquantes_requises": ["SQL", "Machine Learning"], "manquantes_souhaitees": ["Git"],
            "detail_requises": [], "detail_souhaitees": []}


@pytest.mark.parametrize("panne", [
    lambda: flux("Début du feedback", erreur=erreur_reseau()),   # coupure PENDANT l'écriture
    lambda: flux(),                                              # réponse vide
    erreur_429("free-models-per-day"),                           # quota avant le premier mot
])
def test_feedback_de_secours(faux_llm, panne):
    faux_llm.reponses["redaction"] = [panne]
    infos_cv, infos_offre = llm.InfosCV(nom="Sara"), llm.InfosOffre(titre="Data Scientist")
    texte = llm.generer_feedback_candidat(infos_cv, infos_offre, RESULTAT, "cv_x", "offre_x")
    assert texte.startswith(llm.MESSAGE_SECOURS)
    assert "42.0/100" in texte and "SQL, Machine Learning" in texte and "Début du feedback" not in texte
    assert not list((faux_llm.dossier / "cache").glob("feedback_*")) if (faux_llm.dossier / "cache").exists() else True


def test_synthese_de_secours(faux_llm):
    faux_llm.reponses["redaction"] = [erreur_429()]
    texte = llm.generer_synthese_recruteur(llm.InfosCV(nom="Sara"), llm.InfosOffre(), RESULTAT, "cv_x", "offre_x")
    assert texte.startswith(llm.MESSAGE_SECOURS) and "42.0/100" in texte


# ---------------------------------------------------------------- 4. Application complète (app.py)
# Ces tests chargent Gradio et le modèle d'embeddings (quelques secondes), toujours sans appel réel au LLM.
@pytest.fixture
def app():
    import app as module_app
    return module_app


def derniere_sortie(generateur):
    sorties = list(generateur)      # une exception ferait échouer le test ici
    score, competences, feedback = sorties[-1]
    return unescape(score), competences, feedback   # unescape : &#x27; -> ' pour comparer le texte


def test_application_llm_en_panne_resultat_quand_meme(faux_llm, app, tmp_path):
    faux_llm.reponses.update(cv=[erreur_429()], offre=[erreur_429()], redaction=[erreur_429()])
    (tmp_path / "cv.txt").write_text(TEXTE_CV, encoding="utf-8")
    score, competences, feedback = derniere_sortie(app.analyser_candidat(str(tmp_path / "cv.txt"), TEXTE_OFFRE))
    assert "jauge" in score and "Analyse simplifiée du CV" in score and "Analyse simplifiée de l'offre" in score
    assert "carte-erreur" not in score and "Python" in competences
    assert llm.MESSAGE_SECOURS in feedback


def test_application_json_coupe_puis_complet(faux_llm, app, tmp_path):
    faux_llm.reponses.update(cv=[reponse(JSON_CV[:80], fin="length"), reponse(JSON_CV)], redaction=[lambda: flux("Bon profil.")])
    (tmp_path / "cv.txt").write_text(TEXTE_CV, encoding="utf-8")
    score, competences, feedback = derniere_sortie(app.analyser_candidat(str(tmp_path / "cv.txt"), TEXTE_OFFRE))
    assert "Analyse simplifiée du CV" not in score and "Analyse simplifiée de l'offre" in score   # offre : 429
    assert feedback.endswith("Bon profil.")


@pytest.mark.parametrize("contenu, offre, attendu", [
    (b"%PDF-1.4 fichier tronque", TEXTE_OFFRE, "illisible ou endommagé"),
    (None, "Cherche data scientist.", "trop courte"),
])
def test_application_erreur_une_seule_carte(faux_llm, app, tmp_path, contenu, offre, attendu):
    chemin = tmp_path / "cv.pdf"
    if contenu:
        chemin.write_bytes(contenu)
    sorties = list(app.analyser_candidat(str(chemin) if contenu else str(tmp_path / "absent.txt"), offre))
    score, competences, feedback = sorties[-1]
    assert score.count("carte-erreur") == 1 and attendu in score
    assert "carte-etat" not in score and competences == ""        # la carte de progression a disparu
    assert faux_llm.appels == []                                  # aucun appel pour un fichier refusé


def test_classement_llm_en_panne(faux_llm, app, tmp_path):
    faux_llm.reponses.update(cv=[erreur_reseau()], offre=[erreur_reseau()])
    (tmp_path / "cv1.txt").write_text(TEXTE_CV, encoding="utf-8")
    (tmp_path / "abime.pdf").write_bytes(b"pas un pdf")
    tableau, analyses, _ = app.classer_cvs(TEXTE_OFFRE, [str(tmp_path / "cv1.txt"), str(tmp_path / "abime.pdf")],
                                           progress=lambda *a, **k: None)
    assert "analyse simplifiée" in tableau and "abime.pdf" in tableau and len(analyses) == 1


def test_journal_ecritures_simultanees(faux_llm):
    """Bug trouvé par le test de résistance : CV et offre en plan B en même temps -> lignes mélangées."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=8) as executeur:
        list(executeur.map(lambda i: llm.journaliser({"evenement": "test", "document": f"doc{i}", "texte": "x" * 5000}),
                           range(200)))
    lignes = (faux_llm.dossier / "logs" / "extractions.jsonl").read_text("utf-8").splitlines()
    assert len(lignes) == 200 and all(json.loads(l)["evenement"] == "test" for l in lignes)
