# CLAUDE.md — Analyseur intelligent de CV et d'offres d'emploi

## Contexte
- Projet académique du module « IA générative textuelle » (EMSI, 5e année IA & Sciences des Données), réalisé en binôme.
- Sujet : analyseur intelligent de CV et d'offres d'emploi (matching CV ↔ offre, score, compétences manquantes, feedback).
- C'est un **PROTOTYPE SIMPLE**, pas une application de production.

## Choix techniques (fixés — ne pas les changer sans demander)
- **Python 3.13**, environnement virtuel dans `.venv`, sous **Windows + PowerShell**.
- **LLM** : OpenRouter via la bibliothèque `openai` (API compatible OpenAI).
  - Modèle principal (testé et fonctionnel) : `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free`
  - Modèles de secours dans `.env` (`LLM_MODELS_FALLBACK`, séparés par des virgules) : `google/gemma-4-31b-it:free`,
    `google/gemma-4-26b-a4b-it:free`, `openrouter/free`. Bascule AUTOMATIQUE (429 répétés ou erreur 5xx) dans `envoyer_requete`.
  - `test_llm.py` affiche le modèle demandé et le modèle qui a réellement répondu (`reponse.model`).
  - Pas d'Ollama ni de LLM local.
- **Configuration** : fichier `.env` (chargé avec `python-dotenv`) contenant `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`, `LLM_MODELS_FALLBACK`. Toujours lire ces valeurs avec `os.getenv`, jamais en dur.
- **Embeddings** : `sentence-transformers`, modèle `intfloat/multilingual-e5-base`.
- **Lecture** : `pymupdf` (utiliser `import pymupdf`, **pas** `fitz`), `python-docx`, OCR `easyocr` (optionnel, seulement si < 100 caractères).
- **Tests** : `pytest` (dossier `tests/`).
- **Interface** : Gradio.
- **Baseline** : TF-IDF avec scikit-learn.
- **Interdits** : FastAPI, base de données, Celery, comptes utilisateurs.

## Structure cible
```
cv-matcher/
├── data/cvs/, data/offres/   (jeu de CALIBRAGE, documents fictifs)
├── data/test/cvs, data/test/offres (jeu de TEST : jamais utilisé pour régler les seuils)
├── extract.py   (lecture PDF/DOCX/TXT, colonnes, texte caché, OCR, nettoyage, verifier_offre)
├── llm.py       (appels LLM avec secours, extraction JSON v2, post-traitement Python, feedback)
├── synonymes.py (dictionnaire FR/EN + acronymes, normalisation des compétences et langues)
├── matching.py  (profils structurés, exigences, score explicable en 4 parties, TF-IDF)
├── verification.py (contrôles après génération + détection d'injection, 0 appel)
├── app.py       (interface Gradio : onglet Candidat, onglet Recruteur)
├── test_llm.py  (test de connexion au LLM)
├── verif_extraction.py (vérifie que les JSON du cache n'inventent rien)
├── tests/       (pytest 63 tests, eval.py 35 règles, resistance.py, calibrer.py, jeu.py, attendus.py, creer_jeu_de_donnees.py, exemples/)
├── data/cache/  (JSON extraits <cle>__v2.json + feedback_/synthese_ ..__v2.txt : évite de rappeler le LLM)
├── resultats/calibration.md     (seuils du matching v2 + historique v1, comparaison sémantique / TF-IDF)
├── resultats/evaluation.md      (généré par tests/eval.py)
├── resultats/hallucinations.md  (évaluation du feedback avant/après correctifs de prompt)
├── resultats/performances.md    (temps par étape avant/après optimisation, réglages reasoning testés)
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
  - Vitesse (mesures : `resultats/performances.md`, 85 s -> ~30 s) :
    - `REASONING_EXTRACTION = {"enabled": False}` + `MAX_TOKENS_EXTRACTION = 800` (via `extra_body` OpenRouter) ;
    - `REASONING_REDACTION = {"effort": "low"}` + `MAX_TOKENS_REDACTION = None` : NE PAS couper la réflexion du feedback
      (sans réflexion, il inventait des faits) et NE PAS limiter max_tokens quand la réflexion est active (elle compte dans la limite) ;
    - `extraire_cv_et_offre()` : extractions CV et offre en parallèle (ThreadPoolExecutor).
    - `google/gemma-4-26b-a4b-it:free` testé le 02/12/2026 : erreur 429 (fournisseur saturé), non mesuré.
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
  - Progression : carte « Étape n sur 4 » (`html_etat`) pendant l'analyse candidat ; `gr.Progress` pour le classement et la synthèse.
  - Temps de chaque étape affichés dans le terminal du serveur (lignes `[temps] ...`).
  - Aucune logique métier dans app.py : il appelle extract.py, llm.py et matching.py.
  - Interface soignée (démo jury) : thème `gr.themes.Soft` aux couleurs EMSI (vert #1E7B3C, bleu #1F3864, police Inter + polices système de secours),
    CSS dans `assets/style.css`, logo `assets/logo.svg` (monogramme « CV ») inséré dans la page. Gradio 6 : `theme`, `css_paths`, `head`
    et `footer_links=[]` se passent à `demo.launch()`.
  - **Aucun emoji dans l'interface** (demande explicite : trop « généré par IA »). Pas d'étincelles, de dégradés violets ni de « propulsé par l'IA ».
    Icônes = Lucide (licence ISC) dans `assets/icons/`, stroke-width 1.75, insérées en SVG inline par `icone(nom)` (couleur = currentColor).
    Icônes des boutons : CSS `::before` + masque ; l'image vient d'une variable CSS `--icone-bouton` (data URI) générée par
    `variables_icones_boutons()` et passée via `launch(head=...)` (Gradio 6 refuse de servir les fichiers de assets/, même avec allowed_paths).
  - Affichage HTML (gr.HTML) : jauge circulaire (rouge < 40, orange 40-69, vert ≥ 70), badges de compétences, tableau de classement
    avec rang dans un cercle (vert 1er, bleu 2e, gris ensuite) et sous-titre « N candidats analysés ».
    Scores toujours affichés avec une décimale (`{score:.1f}` : 68.0, 20.5).
  - Contrastes vérifiés (WCAG AA ≥ 4.5) en clair et en sombre : le texte secondaire du thème est `*neutral_600` en clair
    (le gris par défaut ne donnait que 2.56:1), `*neutral_400` en sombre.
  - Piège Gradio 6 : Gradio réécrit le CSS ; un raccourci contenant `var()` suivi d'une de ses sous-propriétés dans la même règle
    (ex. `border-color: var(--x)` puis `border-top-color: ...`) est perdu → écrire chaque propriété séparément.
  - Piège Gradio 6 : la règle `.prose *` recolore aussi les tracés des SVG → `.icone * { color: inherit; }` et la couleur se pose sur le `<svg>` lui-même.
  - Piège Windows : `TaskStop` arrête la fenêtre PowerShell mais pas le Python du serveur ; avant de relancer app.py, arrêter les
    processus python dont la ligne de commande contient `cv-matcher` et `app.py` (sinon le nouveau serveur part sur le port 7861).
  - Piège Gradio 6 : `elem_classes` est appliqué à DEUX éléments imbriqués (bloc + zone .prose) → le CSS neutralise `.carte .carte`.
  - Les composants ont des `elem_id` (cv-candidat, offre-candidat, bouton-analyser, feedback, offre-recruteur, cvs-recruteur, bouton-classer, tableau, bouton-synthese, synthese) pour les tests Playwright.

- ✅ Finalisation : README.md, .env.example, requirements.txt à jour ; .env vérifié comme ignoré par Git.
- ✅ Robustesse (02/12/2026, 5 phases) — ce qui REMPLACE les descriptions plus haut quand elles diffèrent :
  - `extract.lire_document(chemin, ocr=True)` (PDF/DOCX/TXT, 10 Mo max, `ErreurLecture` avec message FR) et
    `extract.verifier_offre(texte)` (nettoyage HTML/emojis, refus < 30 mots) sont les points d'entrée à utiliser.
  - Prompts d'extraction v2 (`VERSION_PROMPTS = "v2"` dans la clé de cache) : soft skills séparés, dates, projets, missions,
    années/niveau requis, document encadré par des balises (anti-injection), mode JSON (`response_format`).
    **Changer un prompt d'extraction => incrémenter VERSION_PROMPTS** (sinon l'ancien cache est réutilisé).
  - Le cache contient la réponse BRUTE du LLM ; `completer_cv` / `completer_offre` (synonymes, ancrage des compétences et
    soft skills, années d'expérience, niveau) sont recalculés à chaque lecture, sans appel.
  - `matching.calculer_score(infos_cv, infos_offre)` (plus de textes bruts) : 4 parties (POIDS en tête de matching.py),
    seuils v2 : SIM_MIN 0.80, SIM_MAX 0.92, SEUIL_PROCHE_PHRASE 0.92 (voie embeddings exigence<->phrase quasi désactivée).
  - `llm.envoyer_requete` : backoff [5, 10] s par modèle, puis modèles de secours ; `QuotaJournalierAtteint` (message
    "per-day") arrête tout sans essayer les secours ; options refusées par un modèle (400) retirées et mémorisées.
  - `verification.verifier_texte_genere` relit feedback et synthèse (diplôme supposé, niveau de langue, compétence absente
    en point fort ou conseillée, pourcentage inventé) ; `detecter_injection` signale les consignes visibles dans un CV.
  - Banc : `python -m pytest tests -q` (63 tests, 0 appel) ; `python tests/eval.py` (35/35 règles, 0 appel si en cache).
  - Jeu de données régénérable : `python tests/creer_jeu_de_donnees.py` (le CV scanné nécessite l'OCR : ~10-90 s).
- Dépôt Git créé (commit initial 12f9bdf). Ne pas commiter / pousser sans demande de l'utilisateur ;
  le push GitHub attend l'adresse du dépôt de l'utilisateur.

## Points connus / limites
- Les scores e5 sont compressés (0,79-0,90 pour des compétences sans rapport) : revérifier les seuils sur de vrais CV.
- Le cache n'est pas invalidé automatiquement : après modification d'un prompt ou des seuils, supprimer les fichiers concernés dans data/cache/ (un CV modifié change d'empreinte, donc il est réanalysé automatiquement).
- Fichiers orphelins sans danger dans data/cache/ : tous les fichiers SANS suffixe `__v2` (anciennes versions des prompts, plus jamais lus).
- Calibrage : la voie embeddings « exigence <-> phrase d'expérience » n'est pas fiable (faux positifs 0.912 > vrais 0.903).
- Score plafonné à `PLAFOND_BASE + PLAFOND_PENTE x couverture des requises` (10 + %) dans matching.py (05/12/2026) : corrige l'ancien plancher ~30/100 d'un CV sans compétence commune.
- OCR easyocr : modèles téléchargés au premier usage (~100 Mo), plusieurs secondes par page.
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
- Démo (05/12/2026) : feedback + synthèse en cache pour l'offre Data Scientist junior (clé `offre_583c4f9d54cb`) ×
  cv_test_data_scientist (81,4), cv_junior_sans_experience (52,6), cv_test_developpeur_web (10,0). La synthèse « bonne »
  garde VOLONTAIREMENT son alerte diplôme (exemple de vérification pour le jury). Vérificateur : règles 5 (nom de champ
  recopié) et 6 (profil dit similaire alors que < 50) ajoutées ; bilan dans `resultats/hallucinations.md` section 8.
- Robustesse LLM (05/12/2026) : `MAX_TOKENS_EXTRACTION = 3000` (800 coupait le JSON d'un CV dense : vrai CV = 881 tokens,
  CV très dense = 1702), relance à 6000 si `finish_reason = length`, `lire_json` (json-repair + `valider_tolerant`),
  journal `data/logs/extractions.jsonl` (verrou : écritures parallèles), client `timeout=90, max_retries=1`.
  Plan B : `extraire_infos_cv/offre(..., secours=True)` -> `infos_*_sans_llm` (champ `plan_b` = motif, jamais en cache),
  expérience non évaluée ; `feedback_minimal` / `synthese_minimale` (préfixe `MESSAGE_SECOURS`). tests/jeu.py utilise
  `secours=False`. app.py : aucune exception vers Gradio (`html_erreur` remplace la carte de progression).
  Consigne « description courte » ajoutée SANS changer VERSION_PROMPTS (exception assumée, cache v2 conservé).
  Tests : 63 pytest (dont tests/test_pannes_llm.py, mocks), eval 35/35, `tests/resistance.py` 10/10 sans plantage.
  Vrai CV de l'utilisateur dans data/test/cvs/ (données personnelles : demander avant tout commit/push).
