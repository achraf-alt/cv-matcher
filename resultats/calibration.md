# Calibration du matching (matching.py)

*Date : 01/12/2026 — modèle d'embeddings : `intfloat/multilingual-e5-base` — données : 2 CV fictifs × 2 offres fictives.*

## 1. Méthode

- **Compétences** : chaque compétence de l'offre est comparée à toutes les compétences du CV (similarité cosinus entre embeddings, préfixe `query: ` des deux côtés car la comparaison est symétrique). On garde la meilleure correspondance.
- **Similarité globale** : embedding de l'offre entière (`query: `) contre embedding du CV entier (`passage: `), ramené à 0-100 par une mise à l'échelle linéaire entre `SIM_MIN` et `SIM_MAX`.
- **Score final** = 50 % similarité globale + 50 % couverture des compétences (présente = 1, proche = 0,5, manquante = 0 ; requises ×2, souhaitées ×1).
- **Calibration** : on observe les scores de paires dont on connaît la bonne réponse, puis on place les seuils dans l'écart entre les « vraies » et les « fausses » correspondances.

## 2. Observation clé : les scores e5 sont compressés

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

## 3. Seuils retenus

| Paramètre | Valeur initiale | Valeur calibrée | Justification |
|---|---|---|---|
| `SEUIL_PRESENTE` | 0,90 | **0,95** | seules les correspondances (quasi) identiques comptent comme présentes |
| `SEUIL_PROCHE` | 0,85 | **0,91** | juste au-dessus du pire faux positif (0,897) |
| `SIM_MIN` | 0,70 | **0,80** | les paires sans rapport sont vers 0,82 : elles doivent tomber près de 0 |
| `SIM_MAX` | 0,90 | 0,90 | inchangé |

## 4. Résultats : sémantique vs TF-IDF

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

## 5. Interprétation et limites

- Les deux méthodes classent correctement les 4 paires. L'approche sémantique sépare **plus nettement** les bonnes et les mauvaises paires et fournit en plus la liste des compétences manquantes.
- TF-IDF fonctionne ici parce que les CV et les offres de test utilisent **les mêmes mots** (« Python », « React »…). Il ne reconnaît ni les synonymes, ni les traductions, ni les proximités (TypeScript/JavaScript). L'avantage du sémantique devrait être plus visible sur des CV formulés différemment de l'offre (test à ajouter).
- TF-IDF est calculé sur seulement 2 documents (IDF peu informatif) et sans liste de mots vides français.
- **Calibration faite sur 4 documents fictifs seulement** : la marge entre 0,897 et 0,912 est étroite ; les seuils doivent être revérifiés sur des CV réels.
- e5 ne lit que les 512 premiers tokens : la similarité globale ignore la fin d'un CV très long (les compétences, elles, sont comparées une par une).
