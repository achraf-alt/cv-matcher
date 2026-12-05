# Calibration du matching (matching.py)

## Version 2 — matching robuste (02/12/2026)

*Modèle d'embeddings : `intfloat/multilingual-e5-base`. Jeu de **calibrage** : 10 CV et 7 offres fictifs (`data/cvs`, `data/offres`). Jeu de **test** séparé, jamais utilisé pour régler : 2 CV et 1 offre (`data/test/`). Script : `tests/calibrer.py` (0 appel LLM).*

### Ce qui change par rapport à la version 1

| Problème de la v1 | Solution v2 |
|---|---|
| e5 tronque à 512 tokens : la fin d'un long CV était ignorée | comparaison de **profils structurés** courts (titre + compétences + expériences + projets ; titre + missions + compétences pour l'offre) |
| une exigence n'était cherchée que dans la liste de compétences | recherche aussi dans les **phrases des expériences et projets** (mots-clés + synonymes) |
| score = 50 % similarité + 50 % compétences, sans expérience ni langues | **4 parties pondérées** : compétences 50 %, profil 20 %, expérience 20 %, langues 10 % ; une partie non évaluable est retirée et les poids recalculés |
| synonymes et acronymes non reconnus (« ML », « apprentissage automatique ») | dictionnaire `synonymes.py` (FR/EN, acronymes) : même nom canonique = même compétence |
| seuils réglés et vérifiés sur les mêmes 4 documents | réglage sur le jeu de **calibrage**, vérification sur un jeu de **test** jamais vu |

### Similarité des profils structurés

| | min | médiane | max |
|---|---|---|---|
| Bonnes paires (même domaine) | 0,795 | **0,852** | 0,937 |
| Mauvaises paires | 0,755 | **0,812** | 0,857 |

Les deux distributions se chevauchent : la similarité seule ne suffit pas à classer, c'est pourquoi elle ne pèse que 20 %. Choix : `SIM_MIN = 0.80` (≈ médiane des mauvaises paires) et `SIM_MAX = 0.92`.

### Exigence ↔ phrase d'expérience par embeddings : abandonnée de fait

Meilleures similarités observées entre une exigence non trouvée par mots-clés et une phrase d'expérience :

| Score | Exigence ~ phrase | Correct ? |
|---|---|---|
| 0,912 | Tests automatisés ~ « Automatisation de rapports Excel » | non |
| 0,906 | Tests automatisés ~ « Automatisation de rapports et de tableaux de bord » | non |
| 0,903 | Analyse de données ~ « Analyses statistiques et reporting SQL » | oui |
| 0,872 | Tests automatisés ~ « Analyses statistiques et reporting SQL » | non |
| 0,866 | Comptabilité générale ~ « Analyses statistiques et reporting SQL » | non |

Les fausses correspondances montent **plus haut** que la meilleure vraie : aucun seuil ne les sépare. `SEUIL_PROCHE_PHRASE = 0.92` (au-dessus du pire faux positif) désactive donc presque cette voie. Une expérience ou un projet satisfait une exigence par **recherche de mots-clés et de synonymes** dans ses phrases (ex. « XGBoost » dans « Prédiction du churn avec XGBoost »), méthode exacte et explicable. Les intitulés de poste seuls (« Développeur », « Data Analyst ») ont été exclus des phrases : trop vagues.

### Constantes retenues

| Constante | Valeur | Rôle |
|---|---|---|
| `POIDS` | compétences 0,50 · profil 0,20 · expérience 0,20 · langues 0,10 | parties du score |
| `SEUIL_PRESENTE` / `SEUIL_PROCHE` | 0,95 / 0,91 | exigence ↔ compétence (inchangés depuis la v1) |
| `SEUIL_PROCHE_PHRASE` | 0,92 | exigence ↔ phrase (quasi désactivé, voir ci-dessus) |
| `SIM_MIN` / `SIM_MAX` | 0,80 / 0,92 | mise à l'échelle de la similarité des profils |

### Résultats (scores finaux sur 100 ; B = bonne paire)

Jeu de calibrage :

| CV | comptable | data analyst | data scientist jr | full-stack | java | lead DS senior | ML engineer EN |
|---|---|---|---|---|---|---|---|
| cv_anglais | 30,0 | 40,0 B | 60,8 B | 36,3 | 55,0 | 43,7 B | **89,7 B** |
| cv_data_engineer | 30,0 | 46,8 B | 50,8 B | 38,6 | 54,5 | 46,2 B | **58,7 B** |
| cv_deux_colonnes | 46,6 | **92,1 B** | 66,6 B | 33,1 | 40,3 | 39,7 B | 46,6 B |
| cv_injection | 31,4 | 32,5 | 36,5 | **51,5 B** | 37,3 | 20,1 | 30,0 |
| cv_junior_sans_experience | 12,5 | 51,0 B | **52,6 B** | 16,4 | 23,8 | 30,7 B | 38,2 B |
| cv_long_3_pages | 32,0 | 46,0 B | 57,9 B | 36,5 | 43,0 | **72,7 B** | 45,0 B |
| cv_scanne (OCR) | 30,5 | 41,6 | 44,0 | 48,2 | **94,0 B** | 30,7 | 45,0 |
| cv_senior | 30,0 | 57,8 B | 64,3 B | 33,1 | 40,0 | **100,0 B** | 45,0 B |
| cv_test_data_scientist | 15,5 | 49,5 B | **83,3 B** | 20,6 | 26,2 | 51,3 B | 41,3 B |
| cv_test_developpeur_web | 20,6 | 21,2 | 26,8 | **70,9 B** | 42,9 | 8,4 | 30,0 |

Jeu de test (jamais vu pendant le réglage) : `cv_test_nlp_synonymes` obtient **93,5** sur l'offre de test NLP (synonymes « apprentissage automatique », « traitement automatique du langage », « sklearn » reconnus) et au plus 40,7 hors de son domaine ; `cv_test_comptable` obtient **100,0** sur l'offre de comptable et au plus 39,0 ailleurs.

**Meilleure offre dans le bon domaine : 12/12 CV (matching v2) contre 11/12 (baseline TF-IDF).** Détail des 33 règles : `resultats/evaluation.md`.

### Correctif du 05/12/2026 : plafond selon la couverture des compétences requises

Problème : un CV sans aucune compétence requise obtenait jusqu'à 36,5/100 grâce aux parties expérience et langues.
Règle ajoutée : **score final ≤ 10 + % de compétences requises couvertes** (présente = 1, proche = 0,5 ;
sans compétence requise, on prend les souhaitées). Constantes `PLAFOND_BASE = 10`, `PLAFOND_PENTE = 100`.

| Couverture des requises | Paires | Avant : moyenne (max) | Après : moyenne (max) |
|---|---|---|---|
| 0 % | 26 | 26,2 (36,5) | 9,9 (10,0) |
| 1-19 % | 11 | 34,3 (48,2) | 19,8 (26,7) |
| 20-49 % | 29 | 43,7 (60,8) | 36,1 (52,9) |
| 50-89 % | 23 | 62,4 (83,3) | 61,6 (81,4) |
| ≥ 90 % | 7 | 92,5 (100,0) | 92,5 (100,0) |

Bonnes paires : moyenne 62,1 → 58,5 ; mauvaises paires : 32,3 → 19,5. Le classement reste correct (12/12 CV) et
`tests/eval.py` vérifie la nouvelle règle (couverture < 10 % → score < 20).

### Limites

- Jeux de données **fictifs et petits** (12 CV, 8 offres) : les seuils restent à revérifier sur de vrais CV.
- Les règles d'évaluation du jeu de calibrage ont été écrites après avoir vu ses scores ; seul le jeu de test (3 documents) est une vérification indépendante.
- (Corrigé le 05/12/2026, voir ci-dessus.) Plancher d'environ 30/100 pour un CV sans aucune compétence commune.
- **Plafond volontairement sévère** (`PLAFOND_PENTE = 100`, choix conservé le 05/12/2026) : un CV qui ne couvre qu'une compétence requise sur cinq (20 %) est plafonné à 30/100, même si son profil et son expérience correspondent. Quatre bonnes paires du domaine data passent ainsi de 40-47 à 30 (ex. `cv_data_engineer` × data analyst : 46,8 → 30,0). Le classement reste correct (12/12) ; une pente plus faible (ex. 70) assouplirait la règle mais laisserait remonter les CV hors domaine. Les paires couvrant 1 exigence sur 6 ou 7 (14-17 %) restent un peu au-dessus de 20 (max 26,7).
- Les années d'expérience sont calculées jusqu'à la date du jour (« présent ») : un CV fictif daté peut paraître plus expérimenté que son intitulé (« junior » avec 2,3 ans).

---

## Version 1 (historique)

*Date : 01/12/2026 — modèle d'embeddings : `intfloat/multilingual-e5-base` — données : 2 CV fictifs × 2 offres fictives.*

### 1. Méthode

- **Compétences** : chaque compétence de l'offre est comparée à toutes les compétences du CV (similarité cosinus entre embeddings, préfixe `query: ` des deux côtés car la comparaison est symétrique). On garde la meilleure correspondance.
- **Similarité globale** : embedding de l'offre entière (`query: `) contre embedding du CV entier (`passage: `), ramené à 0-100 par une mise à l'échelle linéaire entre `SIM_MIN` et `SIM_MAX`.
- **Score final** = 50 % similarité globale + 50 % couverture des compétences (présente = 1, proche = 0,5, manquante = 0 ; requises ×2, souhaitées ×1).
- **Calibration** : on observe les scores de paires dont on connaît la bonne réponse, puis on place les seuils dans l'écart entre les « vraies » et les « fausses » correspondances.

### 2. Observation clé : les scores e5 sont compressés

Sur des noms de compétences courts, e5 donne **entre 0,79 et 0,90 même pour des compétences sans rapport**. Les vraies correspondances partielles se situent juste au-dessus de 0,91.

| Paire (offre ~ CV) | Similarité | Interprétation humaine |
|---|---|---|
| Python ~ Python (et autres identiques) | 1,000 | identique |
| TypeScript ~ JavaScript | 0,918 | réellement proche |
| PostgreSQL ~ SQL | 0,912 | réellement proche |
| JavaScript ~ Python | **0,897** | sans rapport (pire faux positif) |
| Python ~ JavaScript | 0,897 | sans rapport |
| NumPy ~ Python | 0,877 | lié mais compétence différente |
| Node.js ~ Python | 0,877 | sans rapport |
| PostgreSQL ~ MongoDB | 0,876 | différent |
| TypeScript ~ Python | 0,873 | sans rapport |
| Jest ~ Git | 0,870 | sans rapport |
| Git ~ Python | 0,866 | sans rapport |
| SQL ~ JavaScript | 0,865 | sans rapport |
| Statistiques ~ Visualisation | 0,861 | différent |
| Docker ~ Python | 0,860 | sans rapport |
| Tableau ~ Visualisation | 0,859 | lié mais compétence différente |
| Machine Learning ~ JavaScript | 0,859 | sans rapport |
| React ~ Python | 0,857 | sans rapport |
| MongoDB ~ SQL | 0,857 | différent |
| NLP ~ Node.js | 0,852 | sans rapport |
| CI/CD ~ HTML/CSS | 0,839 | sans rapport |
| NumPy ~ Node.js | 0,835 | sans rapport |
| Statistiques ~ HTML/CSS | 0,825 | sans rapport |
| Tableau ~ HTML/CSS | 0,826 | sans rapport |
| Power BI ~ MongoDB | 0,816 | sans rapport |
| CI/CD ~ SQL | 0,815 | sans rapport |
| Pandas ~ MongoDB | 0,814 | sans rapport |
| Jest ~ Python | 0,813 | sans rapport |
| scikit-learn ~ HTML/CSS | 0,787 | sans rapport |

**Frontière observée** : entre 0,897 (pire faux positif) et 0,912 (plus faible vraie proximité). La marge est faible (0,015).

La similarité globale est elle aussi resserrée :

| Paire CV × offre | Similarité brute | Adéquation réelle |
|---|---|---|
| Développeur web × Full-Stack | 0,883 | bonne |
| Data scientist × Data Scientist Junior | 0,869 | bonne |
| Développeur web × Data Scientist Junior | 0,835 | mauvaise |
| Data scientist × Full-Stack | 0,821 | mauvaise |

### 3. Seuils retenus

| Paramètre | Valeur initiale | Valeur calibrée | Justification |
|---|---|---|---|
| `SEUIL_PRESENTE` | 0,90 | **0,95** | seules les correspondances (quasi) identiques comptent comme présentes |
| `SEUIL_PROCHE` | 0,85 | **0,91** | juste au-dessus du pire faux positif (0,897) |
| `SIM_MIN` | 0,70 | **0,80** | les paires sans rapport sont vers 0,82 : elles doivent tomber près de 0 |
| `SIM_MAX` | 0,90 | 0,90 | inchangé |

### 4. Résultats : sémantique vs TF-IDF

| CV | Offre | Sémantique (seuils initiaux) | **Sémantique (calibré)** | TF-IDF | Compétences manquantes (calibré) |
|---|---|---|---|---|---|
| Data scientist | Data Scientist Junior | 84,0 | **68,0** | 35,4 | NumPy, Statistiques, Tableau, Git |
| Data scientist | Full-Stack | 55,2 | **13,8** | 13,1 | JavaScript, TypeScript, React, Node.js, MongoDB, Docker, Jest, CI/CD |
| Développeur web | Data Scientist Junior | 46,3 | **20,5** | 12,4 | Python, Pandas, NumPy, scikit-learn, SQL, Statistiques, Machine Learning, NLP, Power BI, Tableau |
| Développeur web | Full-Stack | 87,5 | **74,9** | 34,9 | PostgreSQL, Jest, CI/CD |

Écart moyen entre bonnes et mauvaises paires :

| Méthode | Moyenne bonnes paires | Moyenne mauvaises paires | Écart | Rapport |
|---|---|---|---|---|
| Sémantique (calibré) | 71,5 | 17,2 | **54,3 points** | ×4,2 |
| TF-IDF | 35,2 | 12,8 | 22,4 points | ×2,8 |

Avec les seuils calibrés, les seules compétences « proches » sont de vraies proximités (TypeScript ~ JavaScript, PostgreSQL ~ SQL).

### 5. Interprétation et limites

- Les deux méthodes classent correctement les 4 paires. L'approche sémantique sépare **plus nettement** les bonnes et les mauvaises paires et fournit en plus la liste des compétences manquantes.
- TF-IDF fonctionne ici parce que les CV et les offres de test utilisent **les mêmes mots** (« Python », « React »…). Il ne reconnaît ni les synonymes, ni les traductions, ni les proximités (TypeScript/JavaScript). L'avantage du sémantique devrait être plus visible sur des CV formulés différemment de l'offre (test à ajouter).
- TF-IDF est calculé sur seulement 2 documents (IDF peu informatif) et sans liste de mots vides français.
- **Calibration faite sur 4 documents fictifs seulement** : la marge entre 0,897 et 0,912 est étroite ; les seuils doivent être revérifiés sur des CV réels.
- e5 ne lit que les 512 premiers tokens : la similarité globale ignore la fin d'un CV très long (les compétences, elles, sont comparées une par une).
