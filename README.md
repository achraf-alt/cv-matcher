# Analyseur intelligent de CV et d'offres d'emploi

Prototype académique réalisé en binôme pour le module **IA générative textuelle** (EMSI, 5e année IA & Sciences des Données).

L'application compare un CV (PDF) à une offre d'emploi et produit :
- un **score de compatibilité sur 100** ;
- la liste des compétences **présentes, proches et manquantes** ;
- un **feedback rédigé** pour le candidat (points forts, compétences à développer, conseils de reformulation) ;
- pour un recruteur, un **classement de plusieurs CV** et une **synthèse** de chaque candidat.

> ⚠️ Il s'agit d'un **prototype simple**, pas d'une application de production (pas de comptes, pas de base de données).

## Fonctionnement

```
CV (PDF) ──► extract.py ──► texte ──► llm.py (extraction JSON) ──┐
                                                                  ├──► matching.py ──► score /100 + compétences
Offre (texte) ──────────────────────► llm.py (extraction JSON) ──┘          │
                                                                             ▼
                                                     llm.py (feedback candidat / synthèse recruteur)
                                                                             │
                                                                             ▼
                                                                   app.py (interface Gradio)
```

1. **Lecture** : le texte du PDF est extrait avec PyMuPDF et nettoyé.
2. **Extraction structurée** : un LLM transforme le CV et l'offre en JSON (compétences, expériences, formation, langues…), validé par Pydantic.
3. **Matching** (sans LLM) : embeddings `multilingual-e5-base` et similarité cosinus.
   - Score = 50 % similarité globale CV/offre + 50 % couverture des compétences (requises ×2, souhaitées ×1).
   - Une compétence est **présente** si la similarité ≥ 0,95, **proche** si ≥ 0,91, sinon **manquante** (seuils calibrés : voir `resultats/calibration.md`).
4. **Rédaction** : le LLM rédige le feedback à partir des seules données structurées, avec des règles anti-hallucination.
5. **Baseline** : un score TF-IDF permet de comparer l'approche sémantique à une approche par mots-clés.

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
| `LLM_MODEL` | modèle utilisé | `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` |

> 🔒 Le fichier `.env` est exclu de Git (`.gitignore`). Ne le partagez jamais.

Vérifier la connexion au LLM (1 appel) :

```powershell
python test_llm.py
```

## Lancement

```powershell
python app.py
```

Puis ouvrir **http://127.0.0.1:7860** dans un navigateur. Au premier lancement, le modèle d'embeddings (~1 Go) est téléchargé automatiquement.

- **Onglet Candidat** : déposer un CV PDF, coller une offre, cliquer sur « Analyser ». Le score s'affiche immédiatement, puis le feedback apparaît au fur et à mesure (streaming).
- **Onglet Recruteur** : coller une offre, déposer plusieurs CV, cliquer sur « Classer ». Choisir ensuite un CV pour générer sa synthèse (à la demande, pour économiser le quota).
- Des **exemples de démo** (fichiers de `data/`) remplissent les champs en un clic.
- Chaque action indique **combien d'appels au LLM** elle va consommer.

Scripts utiles en ligne de commande :

| Commande | Rôle | Appels LLM |
|---|---|---|
| `python extract.py` | affiche le texte extrait des CV de `data/cvs/` | 0 |
| `python matching.py` | scores de tous les CV face à toutes les offres + baseline TF-IDF | 0 si déjà en cache |
| `python llm.py` | test complet sur une paire CV × offre (extraction, feedback, synthèse) | 0 à 4 |
| `python verif_extraction.py` | vérifie que les JSON extraits n'inventent rien | 0 |

## Structure des fichiers

```
cv-matcher/
├── app.py                 Interface Gradio (onglets Candidat et Recruteur)
├── extract.py             Lecture d'un PDF -> texte nettoyé
├── llm.py                 Appels au LLM : extraction JSON, feedback, synthèse, cache, retry
├── matching.py            Embeddings, similarité cosinus, score /100, baseline TF-IDF
├── verif_extraction.py    Détection d'hallucinations dans les extractions
├── test_llm.py            Test de connexion au LLM
├── data/
│   ├── cvs/               CV de test (fictifs)
│   ├── offres/            Offres de test (fictives)
│   └── cache/             Résultats du LLM mis en cache (non versionné)
├── resultats/
│   ├── calibration.md     Calibration des seuils, comparaison sémantique / TF-IDF
│   └── hallucinations.md  Évaluation des hallucinations du feedback (3 versions)
├── requirements.txt       Dépendances Python
├── .env.example           Modèle de configuration (valeurs factices)
└── .gitignore
```

## Choix techniques

| Besoin | Choix | Raison |
|---|---|---|
| LLM | OpenRouter (modèle gratuit) via la bibliothèque `openai` | API compatible OpenAI, pas de GPU nécessaire ; changement de modèle par une seule variable |
| Lecture PDF | PyMuPDF (`import pymupdf`) | rapide, fiable, sans dépendance externe |
| Validation | Pydantic | garantit la forme du JSON renvoyé par le LLM |
| Embeddings | `intfloat/multilingual-e5-base` (sentence-transformers) | multilingue (français/anglais), exécuté en local, gratuit |
| Baseline | TF-IDF (scikit-learn) | référence classique par mots-clés |
| Interface | Gradio (`gr.Blocks`) | interface web en Python, streaming natif |

Points de conception :
- **Températures** : `0` pour l'extraction (stabilité), `0.3` pour la rédaction (texte naturel, sans créativité).
- **Cache** (`data/cache/`) : chaque extraction et chaque feedback n'est demandé au LLM qu'une fois. Les CV et les offres collées sont identifiés par une **empreinte SHA-256 de leur texte** : deux fichiers de même nom mais de contenu différent ne se mélangent pas.
- **Retry avec backoff** : en cas d'erreur 429, nouvel essai après 5 s, 10 s puis 20 s.
- **Anti-hallucination** : le LLM de rédaction ne voit que les données structurées ; règles de fidélité dans les prompts ; statut du diplôme fourni explicitement.

## Limites connues

- **Quota gratuit limité** (environ 50 requêtes par jour sur OpenRouter) et erreurs 429 fréquentes sur les modèles gratuits.
- **Hallucinations résiduelles** : malgré les règles et les données explicites, le feedback peut encore faire des déductions non fondées (ex. « diplôme pas encore obtenu ») ou des embellissements. Les résultats varient d'une exécution à l'autre. Voir `resultats/hallucinations.md`.
- **Seuils calibrés sur 4 documents fictifs** : la marge entre faux positifs (0,897) et vraies proximités (0,912) est étroite ; à revérifier sur de vrais CV.
- **Scores e5 compressés** : des compétences sans rapport obtiennent 0,79 à 0,90 de similarité, d'où des seuils élevés.
- **Longueur** : e5 ne lit que les 512 premiers tokens ; la similarité globale ignore la fin d'un CV très long.
- **PDF scannés** (images) non pris en charge : pas d'OCR.
- **Cache** : après modification d'un prompt ou des seuils, les résultats en cache ne sont pas mis à jour automatiquement ; il faut supprimer les fichiers concernés dans `data/cache/`.
- **Données de test fictives** : 2 CV et 2 offres seulement.
