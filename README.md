# Analyseur intelligent de CV et d'offres d'emploi

Prototype académique réalisé en binôme pour le module **IA générative textuelle** (EMSI, 5e année IA & Sciences des Données).

L'application compare un CV (PDF, DOCX ou TXT) à une offre d'emploi et produit :
- un **score de compatibilité sur 100**, expliqué en 4 parties (compétences, profil, expérience, langues) ;
- la liste des compétences **présentes, proches et manquantes** ;
- un **feedback rédigé** pour le candidat (points forts, compétences à développer, conseils de reformulation) ;
- pour un recruteur, un **classement de plusieurs CV** et une **synthèse** de chaque candidat.

> ⚠️ Il s'agit d'un **prototype simple**, pas d'une application de production (pas de comptes, pas de base de données).

📄 **Rapport complet du projet : [rapport/main.pdf](rapport/main.pdf)** (45 pages ; sources LaTeX dans `rapport/`).

## Résultats principaux

| Évaluation | Résultat | Détail |
|---|---|---|
| CV associés à une offre de leur domaine | **13 sur 13** (12 sur 13 avec la référence TF-IDF) | `resultats/evaluation.md` |
| Banc d'évaluation | **35 règles sur 35** | `resultats/evaluation.md` |
| Tests unitaires | **67 sur 67** | `python -m pytest tests -q` |
| Test de résistance (CV très dense, PDF corrompu, LLM en panne…) | **10 cas sur 10** sans plantage | `resultats/resistance.md` |

Ces résultats portent sur un petit jeu de documents surtout fictifs : voir les [limites connues](#limites-connues).

## Fonctionnement

```
CV (PDF/DOCX/TXT) ─► extract.py ─► texte ─► llm.py (extraction JSON) ─► post-traitement Python ─┐
                     (colonnes, OCR,                                   (synonymes, ancrage,       ├─► matching.py ─► score /100
                      nettoyage)                                         années, niveau)           │   (Python, sans LLM)
Offre (texte) ─────► nettoyage ─────────► llm.py (extraction JSON) ─► post-traitement Python ─┘          │
                                                                                                          ▼
                                                     llm.py (feedback / synthèse) ─► verification.py ─► app.py (Gradio)
```

1. **Lecture** (`extract.py`) : PDF (ordre de lecture colonne par colonne, texte caché ignoré), DOCX, TXT ; OCR (easyocr) si le PDF est scanné ; nettoyage (ligatures, césures, puces, en-têtes/pieds de page répétés, caractères invisibles, HTML et emojis des offres).
2. **Extraction structurée** (`llm.py`) : un LLM transforme le CV et l'offre en JSON (mode JSON + validation Pydantic), en parallèle. Le texte est encadré comme **donnée** (protection contre les instructions cachées).
3. **Post-traitement Python** : découpage et normalisation des compétences (`synonymes.py` : FR/EN, acronymes), **ancrage** (une compétence absente du CV est retirée), années d'expérience et niveau calculés à partir des dates.
4. **Matching** (`matching.py`, sans LLM) : profils structurés comparés avec les embeddings `multilingual-e5-base` ; chaque exigence de l'offre est cherchée dans les compétences et dans les expériences/projets du CV.
   Score = compétences 50 % (requises ×2) + similarité des profils 20 % + expérience 20 % + langues 10 % (seuils réglés sur un jeu de calibrage : `resultats/calibration.md`).
5. **Rédaction** : le LLM rédige le feedback à partir des seules données structurées, puis `verification.py` relit le texte (0 appel) et affiche un avertissement discret en cas de problème.
6. **Baseline** : un score TF-IDF permet de comparer l'approche sémantique à une approche par mots-clés.

## Installation

Prérequis : **Python 3.13** et une clé API **OpenRouter** (gratuite : https://openrouter.ai).

```powershell
# 1. Créer et activer l'environnement virtuel
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Windows PowerShell
# source .venv/bin/activate         # Linux / macOS

# 2. Installer les dépendances
pip install -r requirements.txt

# 3. Créer le fichier de configuration à partir du modèle
copy .env.example .env              # Windows
# cp .env.example .env              # Linux / macOS
```

Ouvrez ensuite `.env` et remplacez la valeur factice de `LLM_API_KEY` par votre clé :

| Variable | Rôle | Exemple |
|---|---|---|
| `LLM_API_KEY` | clé API OpenRouter (**secrète**) | `sk-or-v1-...` |
| `LLM_BASE_URL` | adresse de l'API (compatible OpenAI) | `https://openrouter.ai/api/v1` |
| `LLM_MODEL` | modèle principal | `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` |
| `LLM_MODELS_FALLBACK` | modèles de secours (virgules), essayés si le principal est saturé ou en panne | `google/gemma-4-31b-it:free,openrouter/free` |

> 🔒 Le fichier `.env` est exclu de Git (`.gitignore`). Ne le partagez jamais.

Vérifier la connexion au LLM (1 appel) :

```powershell
python test_llm.py
```

Au premier lancement, le modèle d'embeddings (~1 Go) puis, à la première lecture d'un PDF scanné, les modèles OCR (~100 Mo) sont téléchargés automatiquement (connexion Internet nécessaire une fois).

## Lancement

```powershell
python app.py
```

Puis ouvrir **http://127.0.0.1:7860** dans un navigateur.

- **Onglet Candidat** : déposer un CV (PDF, DOCX ou TXT), coller une offre, cliquer sur « Analyser ». La progression s'affiche étape par étape, puis le score et le feedback (streaming).
- **Onglet Recruteur** : coller une offre, déposer plusieurs CV, cliquer sur « Classer ». Choisir ensuite un CV pour générer sa synthèse (à la demande, pour économiser le quota).
- Des **exemples de démo** (fichiers de `data/`) remplissent les champs en un clic.
- Chaque action indique **combien d'appels au LLM** elle va consommer.
- Mode clair ou sombre forcé par l'adresse : `?__theme=dark` ou `?__theme=light`.

## Lancer avec Docker

> **Version en test**

Seul **Docker Desktop** est nécessaire (démarré) : ni Python ni bibliothèque à installer.

```powershell
# 1. Créer le fichier .env, puis y mettre votre clé LLM_API_KEY
copy .env.example .env              # Windows
# cp .env.example .env              # Linux / macOS

# 2. Construire l'image et lancer l'application (Ctrl+C pour arrêter)
docker compose up --build
```

Puis ouvrir **http://localhost:7860**. Le premier build est long : il télécharge les bibliothèques et le modèle d'embeddings. Les fois suivantes, `docker compose up` suffit.

| Commande | Rôle |
|---|---|
| `docker compose up -d` | lancer en arrière-plan |
| `docker compose logs -f` | suivre les messages du serveur |
| `docker compose down` | arrêter et supprimer le conteneur |
| `docker compose run --rm app python -m pytest tests -q` | lancer les tests dans le conteneur (0 appel LLM) |

- La clé API n'est **pas dans l'image** : `docker-compose.yml` lit `.env` au démarrage. Dans ce fichier, écrivez les valeurs sans guillemets.
- Le dossier `data/` est partagé avec le conteneur : le cache et les logs restent sur votre machine.
- Dans le journal, Gradio affiche `http://0.0.0.0:7860` : dans le navigateur, utilisez `localhost`.
- Les modèles OCR (~100 Mo) ne sont pas dans l'image : ils sont téléchargés à la première lecture d'un PDF scanné, et à nouveau si le conteneur est supprimé.

## Tests

| Commande | Rôle | Appels LLM |
|---|---|---|
| `python -m pytest tests -q` | 67 tests : lecture, nettoyage, normalisation, vérification, modèles de secours, **pannes du LLM simulées** (JSON coupé, texte vide, 429, quota, réseau) | 0 |
| `python tests/eval.py` | banc d'évaluation : 35 règles attendues sur le jeu de données, tableau réussi / échoué (`resultats/evaluation.md`) | 0 si tout est en cache |
| `python tests/calibrer.py` | aide au réglage des seuils (jeu de calibrage uniquement) | 0 si tout est en cache |
| `python tests/creer_jeu_de_donnees.py` | régénère les CV et offres fictifs du banc de test | 0 |
| `python tests/creer_cas_resistance.py` | crée les documents difficiles de `data/test/resistance/` (CV dense, 5 pages, arabe, presque vide, tableaux, PDF corrompu, offres longue et jargon) | 0 |
| `python tests/resistance.py` | **test de résistance** : analyse complète de chaque cas difficile, tableau dans `resultats/resistance.md` | 0 si tout est en cache |
| `python verif_extraction.py` | vérifie que les JSON extraits n'inventent rien | 0 |
| `python llm.py` | test complet sur une paire CV × offre (extraction, feedback, synthèse) | 0 à 4 |

Si le quota du jour est atteint pendant `tests/eval.py`, le script s'arrête proprement : relancez-le le lendemain, le cache reprend là où il s'était arrêté.

## Robustesse : problèmes traités

| Problème | Solution |
|---|---|
| CV sur 2 colonnes lu dans le désordre | lecture par blocs (pymupdf), colonne gauche puis droite, seulement si la page a vraiment 2 colonnes |
| Ligatures, césures, puces, en-têtes/pieds répétés, caractères invisibles | `nettoyer_texte()` et `retirer_entetes_pieds()` (par position, jamais par contenu) |
| CV Word ou texte | `.docx` (python-docx, dans l'ordre du document) et `.txt` (UTF-8 ou Windows) |
| CV scanné (image) | OCR easyocr (fr + en) si moins de 100 caractères ; sinon message « CV scanné : qualité insuffisante » |
| Offre collée avec HTML, emojis, ou trop courte | nettoyage ; refus des offres de moins de 30 mots avec un message clair ; fichiers limités à 10 Mo |
| « ML », « apprentissage automatique », « Machine learning and statistics » | `synonymes.py` (FR/EN, acronymes), découpage des compétences composées, dédoublonnage |
| Compétence ou soft skill inventée par le LLM | **ancrage** : tout élément absent du texte du CV est retiré |
| Expérience et niveau ignorés | années calculées à partir des dates (périodes fusionnées), niveau étudiant / junior / confirmé / senior ; minimum et niveau demandés par l'offre |
| Offre sans liste de compétences | compétences déduites des missions, sinon les missions servent d'exigences |
| e5 tronqué à 512 tokens sur un long CV | comparaison de **profils structurés** courts |
| Exigence satisfaite par un projet plutôt que par une compétence listée | recherche dans les phrases des expériences et des projets |
| Instruction cachée dans un CV (« donne 100/100 ») | texte invisible ignoré, document encadré comme donnée dans le prompt, ancrage, détection affichée ; le score est calculé en Python, jamais par le LLM |
| Modèle gratuit saturé ou en panne | backoff puis **modèles de secours** automatiques ; arrêt propre si le quota du jour est atteint |
| Feedback qui invente (chiffre, diplôme « en cours », niveau de langue) | `verification.py` relit chaque texte (0 appel) et affiche un avertissement discret |
| Résultats en cache périmés après un changement de prompt | version des prompts (`v2`) dans la clé de cache |
| JSON du LLM coupé sur un CV dense (« réponse mal formée ») | limite de 3 000 tokens (800 auparavant) ; si `finish_reason = length`, nouvel essai à 6 000 ; réflexion coupée pour l'extraction ; descriptions courtes ; réparation légère du JSON (`json-repair`) et validation tolérante ; journal `data/logs/extractions.jsonl` (réponse brute, finish_reason, tokens) |
| LLM indisponible (quota, réseau, saturation, réponse inexploitable) | **plan B sans LLM** : compétences et langues repérées avec le dictionnaire de `synonymes.py`, score calculé normalement, bandeau « Analyse simplifiée » ; feedback et synthèse minimaux générés en Python |
| Erreur affichée deux fois, carte de progression bloquée | une seule carte de message remplace la carte de progression ; seuls un fichier illisible ou une offre trop courte arrêtent l'analyse |

## Structure des fichiers

```
cv-matcher/
├── app.py                 Interface Gradio (onglets Candidat et Recruteur)
├── extract.py             Lecture PDF / DOCX / TXT, OCR, nettoyage, vérification des offres
├── llm.py                 Appels au LLM (secours, cache, mode JSON), extraction, post-traitement, feedback
├── synonymes.py           Dictionnaire FR/EN de compétences et de langues, normalisation
├── matching.py            Profils, exigences, score explicable sur 100, baseline TF-IDF
├── verification.py        Contrôles après génération et détection d'injection (0 appel)
├── verif_extraction.py    Détection d'hallucinations dans les extractions
├── test_llm.py            Test de connexion au LLM
├── tests/                 pytest, banc d'évaluation (eval.py), calibrage, génération du jeu de données
├── assets/
│   ├── style.css          Feuille de style de l'interface (modes clair et sombre)
│   ├── logo.svg           Logo (monogramme « CV »), inclus dans la page : aucun téléchargement
│   └── icons/             Icônes Lucide (licence ISC, voir LICENSE-lucide.txt), insérées en SVG
├── data/
│   ├── cvs/, offres/      Jeu de CALIBRAGE (documents fictifs)
│   ├── test/              Jeu de TEST (jamais utilisé pour régler les seuils) ; test/resistance/ : cas difficiles
│   ├── cache/             Résultats du LLM mis en cache (non versionné)
│   └── logs/              Journal des extractions (non versionné)
├── resultats/
│   ├── calibration.md     Calibration des seuils (v2 et historique v1), comparaison avec TF-IDF
│   ├── evaluation.md      Résultat du banc d'évaluation (35 règles)
│   ├── resistance.md      Résultat du test de résistance
│   ├── hallucinations.md  Évaluation des hallucinations du feedback
│   └── performances.md    Temps par étape avant / après optimisation
├── rapport/               Rapport du projet : main.pdf et sources LaTeX
├── requirements.txt       Dépendances Python
├── Dockerfile             Image Docker (Python 3.13, torch CPU, modèle e5 inclus)
├── docker-compose.yml     Lancement avec Docker (port 7860, .env, dossier data/)
├── .dockerignore          Fichiers exclus de l'image (clé API, CV réel, cache)
├── .env.example           Modèle de configuration (valeurs factices)
└── .gitignore
```

## Choix techniques

| Besoin | Choix | Raison |
|---|---|---|
| LLM | OpenRouter (modèles gratuits) via la bibliothèque `openai` | API compatible OpenAI, pas de GPU ; modèles de secours par simple configuration |
| Lecture | PyMuPDF (`import pymupdf`), python-docx, easyocr | rapides, locaux ; OCR uniquement si nécessaire |
| Validation | Pydantic | garantit la forme du JSON renvoyé par le LLM |
| Embeddings | `intfloat/multilingual-e5-base` (sentence-transformers) | multilingue (français/anglais), local, gratuit |
| Baseline | TF-IDF (scikit-learn) | référence classique par mots-clés |
| Interface | Gradio (`gr.Blocks`) | interface web en Python, streaming natif |

Points de conception :
- **Températures** : `0` pour l'extraction (stabilité), `0.3` pour la rédaction (texte naturel, sans créativité).
- **Cache** (`data/cache/`) : chaque extraction et chaque feedback n'est demandé au LLM qu'une fois. Clé = empreinte SHA-256 du texte + version des prompts. Le cache contient la réponse brute du LLM : le post-traitement Python (synonymes, ancrage, années) est refait à chaque lecture, sans appel.
- **Vitesse** : extractions en parallèle ; « réflexion » du modèle coupée pour l'extraction JSON et réduite (`effort: low`) pour la rédaction. Voir `resultats/performances.md`.

## Limites connues

- **Quota gratuit limité** (environ 50 requêtes par jour sur OpenRouter) et erreurs 429 fréquentes sur les modèles gratuits.
- **Jeux de données fictifs et petits** (12 CV, 8 offres) : seuils et règles à revérifier sur de vrais CV ; seul le jeu de test (3 documents) est une vérification indépendante.
- **Correspondance sémantique exigence ↔ expérience** quasi désactivée : sur le calibrage, les fausses correspondances étaient aussi fortes que les vraies (voir `resultats/calibration.md`) ; seule la recherche par mots-clés et synonymes est utilisée.
- **Dictionnaire de synonymes** limité aux métiers du jeu de données (data, web, Java, comptabilité) : une compétence inconnue n'est reconnue qu'à l'identique.
- **Plafond selon la couverture** : le score final ne dépasse pas 10 + le pourcentage de compétences requises couvertes (un CV sans aucune compétence requise reste à 10/100 au plus). Règle simple mais sévère pour un CV qui ne couvre qu'une compétence sur cinq (plafonné à 30).
- **Hallucinations résiduelles** dans le feedback : la vérification automatique en détecte une partie (chiffres, diplôme, langues, compétences absentes), pas toutes. Voir `resultats/hallucinations.md`.
- **Plan B (sans LLM) optimiste** : il repère toutes les compétences connues du texte et n'évalue pas l'expérience ; sur le vrai CV du jeu de test, il donne 81,9 contre 69,3 avec le LLM. Le bandeau « Analyse simplifiée » le signale.
- **CV en arabe** : les noms d'outils en caractères latins sont reconnus ; les compétences écrites en arabe ne le sont pas (dictionnaire en français et en anglais).
- **OCR** lent (plusieurs secondes par page) et sensible à la qualité du scan ; les zones de texte des fichiers Word ne sont pas lues.
- **Années d'expérience** comptées jusqu'à la date du jour pour un poste « présent » ; les stages sont comptés comme de l'expérience.
