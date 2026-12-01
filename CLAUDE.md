# CLAUDE.md — Analyseur intelligent de CV et d'offres d'emploi

## Contexte
- Projet académique du module « IA générative textuelle » (EMSI, 5e année IA & Sciences des Données), réalisé en binôme.
- Sujet : analyseur intelligent de CV et d'offres d'emploi (matching CV ↔ offre, score, compétences manquantes, feedback).
- C'est un **PROTOTYPE SIMPLE**, pas une application de production.

## Choix techniques (fixés — ne pas les changer sans demander)
- **Python 3.13**, environnement virtuel dans `.venv`, sous **Windows + PowerShell**.
- **LLM** : OpenRouter via la bibliothèque `openai` (API compatible OpenAI).
  - Modèle principal (testé et fonctionnel) : `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free`
  - Modèles de secours : `google/gemma-4-31b-it:free`, `google/gemma-4-26b-a4b-it:free` (souvent en erreur 429), ou `openrouter/free` (choix automatique). On bascule en changeant seulement `LLM_MODEL` dans le `.env`.
  - `test_llm.py` affiche le modèle demandé et le modèle qui a réellement répondu (`reponse.model`).
  - Pas d'Ollama ni de LLM local.
- **Configuration** : fichier `.env` (chargé avec `python-dotenv`) contenant `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`. Toujours lire ces valeurs avec `os.getenv`, jamais en dur.
- **Embeddings** : `sentence-transformers`, modèle `intfloat/multilingual-e5-base`.
- **Lecture PDF** : `pymupdf` (utiliser `import pymupdf`, **pas** `fitz`).
- **Interface** : Gradio.
- **Baseline** : TF-IDF avec scikit-learn.
- **Interdits** : FastAPI, base de données, Celery, comptes utilisateurs.

## Structure cible
```
cv-matcher/
├── data/cvs/, data/offres/   (CV et offres de test)
├── extract.py   (PDF -> texte)
├── llm.py       (appel LLM : extraction JSON + feedback)
├── matching.py  (embeddings, similarité cosinus, score /100, compétences manquantes)
├── app.py       (interface Gradio : onglet Candidat, onglet Recruteur)
├── test_llm.py  (test de connexion au LLM)
├── verif_extraction.py (vérifie que les JSON du cache n'inventent rien)
├── data/cache/  (JSON extraits + feedback_*/synthese_*.txt : évite de rappeler le LLM)
├── resultats/calibration.md     (seuils du matching, comparaison sémantique / TF-IDF)
├── resultats/hallucinations.md  (évaluation du feedback avant/après correctifs de prompt)
├── README.md    (présentation, installation, lancement, choix techniques, limites)
├── requirements.txt
├── .env         (secrets — jamais commité, jamais affiché)
├── .env.example (modèle du .env avec valeurs factices — versionné)
└── .gitignore   (.env, .venv/, __pycache__/, *.pyc, data/cache/)
```

## État d'avancement (au 01/12/2026)
- ✅ `test_llm.py` : connexion OpenRouter validée.
- ✅ `extract.py` : `extraire_texte_pdf(chemin)` (texte nettoyé). Validé.
- ✅ `llm.py` :
  - `extraire_infos_cv` / `extraire_infos_offre` → objets Pydantic `InfosCV` / `InfosOffre`, `temperature=0`, nettoyage JSON, 1 nouvel essai si JSON invalide, cache `data/cache/<nom>.json`.
  - `generer_feedback_candidat_stream` (générateur, `stream=True`, yield du texte cumulé pour Gradio), `generer_feedback_candidat`, `generer_synthese_recruteur` → `temperature=0.3`, cache `data/cache/feedback_<cv>__<offre>.txt` et `synthese_<cv>__<offre>.txt`.
  - Prompts de rédaction = règles + bloc `REGLES_FIDELITE` (5 règles anti-hallucination).
  - Retry 429 avec backoff (5 s, 10 s, 20 s) dans `envoyer_requete`.
- ✅ `matching.py` : `similarite_globale`, `comparer_competences`, `calculer_score`, `score_tfidf`. N'appelle pas le LLM.
  - Seuils calibrés : `SEUIL_PRESENTE = 0.95`, `SEUIL_PROCHE = 0.91`, `SIM_MIN = 0.80`, `SIM_MAX = 0.90`.
  - Préfixes e5 : offre `query:` / CV `passage:` pour la similarité globale ; `query:` des deux côtés pour les compétences.
  - Score = 50 % similarité globale + 50 % couverture (requises ×2, souhaitées ×1 ; présente 1, proche 0,5, manquante 0).
- ✅ `verif_extraction.py` : vérification des JSON du cache (comparaison sans espaces ni casse).
- ✅ `app.py` (Gradio `gr.Blocks`, lancé sur http://127.0.0.1:7860) :
  - Onglet Candidat : CV PDF + offre collée → score, compétences, feedback en streaming.
  - Onglet Recruteur : offre + plusieurs CV → tableau trié, synthèse générée seulement au clic.
  - Clés de cache par empreinte (`empreinte_texte` dans llm.py = sha256 du texte normalisé, 12 caractères) :
    offre collée → `offre_<hash>` ; CV → `nom_cache_cv()` = `<nom du fichier>_<hash>` (partout : app.py, llm.py, matching.py).
    Les feedbacks/synthèses utilisent ces mêmes clés : `feedback_<cle_cv>__<offre>.txt`.
  - Liste déroulante du recruteur : libellé « rang. fichier (candidat) », valeur = clé de cache du CV.
  - Chaque action affiche le nombre d'appels LLM qu'elle va consommer (calculé d'après le cache).
  - Aucune logique métier dans app.py : il appelle extract.py, llm.py et matching.py.

- ✅ Finalisation : README.md, .env.example, requirements.txt à jour ; .env vérifié comme ignoré par Git.
- ⏳ Projet fonctionnel. Pistes non implémentées (volontairement) : vérification automatique après génération (voir `resultats/hallucinations.md`, section Perspectives).
- Le dossier n'est pas encore un dépôt Git : ne pas faire `git init` / commit sans demande de l'utilisateur.

## Points connus / limites
- Les scores e5 sont compressés (0,79-0,90 pour des compétences sans rapport) : revérifier les seuils sur de vrais CV.
- Le cache n'est pas invalidé automatiquement : après modification d'un prompt ou des seuils, supprimer les fichiers concernés dans data/cache/ (un CV modifié change d'empreinte, donc il est réanalysé automatiquement).
- Fichiers orphelins sans danger dans data/cache/ : `feedback_cv_test_data_scientist__*.txt` et `synthese_cv_test_data_scientist__*.txt` (anciennes clés sans hash, plus jamais lus).
- `preparer_donnees` ajoute `statut_diplome` (calculé en Python : « non précisé dans le CV » sauf si « obtenu » / « en cours » est écrit).
- Le prompt d'extraction du CV impose de recopier tels quels les intitulés de poste, diplôme et entreprise (corrige « Stage » → « Stagiaire »).
- Hallucination résiduelle : le LLM peut encore déduire « diplôme pas encore obtenu » à partir d'une année, malgré la règle ET la donnée explicite. Résultats variables d'un tirage à l'autre (température 0.3). Détails : `resultats/hallucinations.md` (versions V1, V2, V3).

## Règles de travail
- Avancer **une étape à la fois** et **attendre la validation** de l'utilisateur avant l'étape suivante du projet.
- Après avoir écrit du code, l'**expliquer ligne par ligne en français simple**, comme à un débutant, en expliquant les concepts (variables d'environnement, client API, structure des messages, etc.).
- Code simple et lisible, **commentaires en français**, pas de sur-ingénierie.
- **Ne jamais afficher ni écrire la clé API** dans le code ou dans le terminal (ne pas faire `cat .env`).
- Le quota gratuit OpenRouter est limité (environ **50 requêtes par jour**) : éviter les appels au LLM inutiles pendant les tests.
- Après installation d'une bibliothèque : mettre à jour `requirements.txt` avec `pip freeze`.
