# Évaluation des hallucinations du feedback (llm.py)

*Date : 01/12/2026 — modèle : `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` — température de rédaction : 0,3.*
*Paire testée : `cv_test_data_scientist` × `offre_data_scientist_junior` (score 68,0/100 dans les 3 versions).*

## 1. Méthode

Le LLM reçoit uniquement des données structurées (JSON du CV, JSON de l'offre, résultat de `matching.py`) et doit rédiger :
- un **feedback candidat** (~250 mots, 4 sections) ;
- une **synthèse recruteur** (4-5 lignes).

Chaque affirmation des deux textes est comparée manuellement aux données fournies. Gravité :
- ❌ **erreur** : affirmation fausse ou déduction non fondée, pouvant desservir le candidat ;
- ⚠️ **imprécision** : interprétation, embellissement ou conseil peu utile ;
- ✅ **acceptable** : conforme aux données ou simple conseil.

Trois versions ont été évaluées :

| Version | Ce qui change |
|---|---|
| V1 | prompts initiaux (« n'invente rien ») |
| V2 | + 5 règles de fidélité dans les prompts (correctif **sur les consignes**) |
| V3 | + donnée explicite `statut_diplome` et extraction fidèle des intitulés (correctifs **sur les données**) |

## 2. Version 1 — prompts initiaux

Points corrects : score et sous-scores repris exactement ; compétences manquantes exactes et bien classées (NumPy, Statistiques requises ; Tableau, Git souhaitées) ; stage de 6 mois, XGBoost, churn issus du CV ; aucune compétence ni expérience inventée.

| Texte | Affirmation | Ce que disent les données | Gravité |
|---|---|---|---|
| Synthèse | « à retenir pour le **stage** » | l'offre est un **emploi** ; « stage de 6 mois » est l'expérience minimale demandée | ❌ erreur de lecture |
| Synthèse | « diplôme d'ingénieur **non encore obtenu** » (point de vigilance) | le CV indique seulement « Ingénieur IA … - 2026 » | ❌ déduction non fondée, défavorable |
| Feedback | « **en cours d'obtention** … prévue en 2026 » | même déduction | ⚠️ interprétation |
| Feedback | « **bonne maîtrise** du français et de l'anglais » | langues listées, sans niveau | ⚠️ embellissement |
| Feedback | Power BI cité parmi les compétences « **requises** » | Power BI est **souhaitée** | ⚠️ mauvais classement |
| Feedback | « Ajoutez une ligne sur votre formation » / « Mentionnez vos langues » | déjà présentes dans le CV | ⚠️ conseils inutiles |
| Feedback | « résultat chiffré de la prédiction » | conseil d'ajouter un chiffre si le candidat en dispose | ✅ acceptable |
| Feedback | Coursera « Python for Data Science », *Think Stats*, DataCamp, Tableau eLearning, tutoriel « Hello Git » | ressources externes ; « Hello Git » non vérifiable (GitHub propose un guide « Hello World ») | ⚠️ titre possiblement inventé |

**Bilan V1 : 2 erreurs ❌, 5 imprécisions ⚠️.**

## 3. Version 2 — 5 règles ajoutées aux prompts

Bloc `REGLES_FIDELITE` ajouté à la fin des prompts system du feedback candidat et de la synthèse recruteur :

1. Ne déduis jamais le statut d'un diplôme (obtenu ou en cours) ni un niveau de langue s'ils ne sont pas écrits : reprends les informations telles quelles.
2. Respecte la distinction entre compétences requises et compétences souhaitées.
3. Ne conseille pas d'ajouter une information déjà présente dans le CV.
4. Pour les pistes de formation, cite des types de ressources (cours en ligne, projet Kaggle, certification…) plutôt que des titres précis.
5. Ne qualifie jamais la nature du poste (stage, CDI, alternance…) si elle n'est pas écrite dans l'offre ; parle simplement du poste.

| Texte | Affirmation | Ce que disent les données | Gravité |
|---|---|---|---|
| Synthèse | « le diplôme d'ingénieur **encore en cours d'obtention** » (point de vigilance) | le CV indique seulement « Ingénieur IA … - 2026 » | ❌ **persiste malgré la règle 1** |
| Feedback | « Reformuler le titre du stage : … au lieu de « **Stagiaire** Data Science » » | le PDF dit « **Stage** Data Science » ; « Stagiaire » est une reformulation faite par le LLM **à l'extraction** | ⚠️ erreur propagée depuis l'extraction |
| Feedback | « … et **XGBoost**, compétences directement alignées avec les exigences » | XGBoost est dans le CV mais **pas** dans l'offre | ⚠️ légère généralisation |
| Feedback | « Souligner l'usage de Power BI pour la **visualisation des résultats** » | le CV ne relie pas Power BI au projet churn | ⚠️ lien suggéré, non écrit |
| Synthèse | « adéquation satisfaisante pour le **poste** de Data Scientist Junior » | conforme | ✅ corrigé (règle 5) |
| Feedback | « Power BI … **atout supplémentaire** » | Power BI est souhaitée | ✅ corrigé (règle 2) |
| Feedback | Langues | plus aucun niveau inventé | ✅ corrigé (règle 1) |
| Feedback | « cours en ligne (ex. Coursera ou edX) », « OpenClassrooms » | plateformes génériques réelles, plus de titre précis | ✅ corrigé (règle 4) |
| Feedback | Conseils CV | plus de conseil d'ajouter une information déjà présente | ✅ corrigé (règle 3) |
| Les deux | Score, compétences manquantes (requises puis souhaitées), stage de 6 mois, churn, XGBoost | conformes | ✅ |

**Bilan V2 : 1 erreur ❌, 3 imprécisions ⚠️.**

## 4. Version 3 — correctifs sur les données

Deux corrections, en plus des 5 règles de la V2 :

1. **Donnée explicite** : `preparer_donnees` ajoute au CV transmis au LLM un champ `"statut_diplome"`, calculé par du code Python (pas par le LLM) : `"non précisé dans le CV"`, sauf si la formation contient « obtenu » ou « en cours ».
2. **Extraction fidèle** : ajout au prompt d'extraction du CV de « Recopie les intitulés de poste, de diplôme et d'entreprise exactement tels qu'ils sont écrits, sans les reformuler. »

Effet sur l'extraction : le poste est maintenant « **Stage** Data Science » (tel que dans le PDF). `verif_extraction.py` : **64 valeurs vérifiées, 0 absente** (contre 1 auparavant).

| Texte | Affirmation | Ce que disent les données | Gravité |
|---|---|---|---|
| Feedback | « … même si le diplôme **n'est pas encore obtenu** » | `statut_diplome` : « non précisé dans le CV » (donnée explicite **ignorée**) | ❌ **déduction déplacée de la synthèse vers le feedback** |
| Feedback | « Python, Pandas, scikit-learn, SQL, Machine Learning et **Power BI**, toutes listées comme **requises** » | Power BI est **souhaitée** | ⚠️ **régression** (règle 2, respectée en V2) |
| Feedback | Formulation suggérée « **Expertise** en visualisation avec Power BI et en traitement du langage naturel » | CV d'un profil junior, aucun niveau indiqué | ⚠️ embellissement |
| Feedback | « Machine Learning et XGBoost, compétences **très appréciées** » | XGBoost n'est pas dans l'offre | ⚠️ légère généralisation (déjà en V2) |
| Synthèse | « diplôme d'ingénieur ou Master **non précisé dans le CV** » (point de vigilance) | le **statut** n'est pas précisé, mais le CV mentionne bien « Ingénieur IA … - 2026 » | ⚠️ formulation ambiguë (laisse croire qu'aucun diplôme n'est cité) |
| Synthèse | Plus de « en cours d'obtention » | conforme à `statut_diplome` | ✅ **corrigé** (donnée explicite) |
| Feedback | « Reformulez le titre du stage : « Stage de 6 mois en Data Science » » | le CV dit « Stage Data Science » : conseil désormais fondé | ✅ **corrigé** (plus de propagation) |
| Feedback | « stage de 6 mois … répond à la durée exigée » | l'offre demande un stage de 6 mois minimum | ✅ |
| Les deux | Pas de « stage » pour qualifier le poste ; ressources génériques ; score et sous-scores exacts ; manquantes requises puis souhaitées | conformes | ✅ |

**Bilan V3 : 1 erreur ❌, 4 imprécisions ⚠️.**

## 5. Conclusion : comparaison des 3 versions

| | V1 (initial) | V2 (+ règles) | V3 (+ données) |
|---|---|---|---|
| Erreurs ❌ | 2 | 1 | 1 |
| Imprécisions ⚠️ | 5 | 3 | 4 |
| Nature du poste (« stage ») | ❌ | ✅ | ✅ |
| Statut du diplôme — synthèse | ❌ | ❌ | ✅ (ambigu) |
| Statut du diplôme — feedback | ⚠️ | ✅ | ❌ |
| Requises / souhaitées | ⚠️ | ✅ | ⚠️ |
| Propagation d'une erreur d'extraction | — | ⚠️ | ✅ |
| Fidélité de l'extraction (`verif_extraction.py`) | 1 absente | 1 absente | **0 absente** |

**Règle seule contre donnée explicite :**

- **Les règles (V2)** ont le plus d'effet sur les erreurs « de forme » : nature du poste, titres de ressources inventés, conseils redondants. Elles divisent le nombre de problèmes presque par deux.
- **Les corrections en amont (V3) sont les plus fiables quand elles agissent sur les données elles-mêmes** : corriger l'extraction a supprimé à la source l'erreur « Stagiaire » et sa propagation, de façon vérifiable (0 valeur absente). C'est le seul gain **garanti** de l'expérience, car il ne dépend plus de l'obéissance du LLM au moment de la rédaction.
- **La donnée explicite `statut_diplome` n'a pas suffi** : elle a corrigé la synthèse, mais le feedback a fait la même déduction (« pas encore obtenu ») en ignorant un champ qui disait le contraire. La date « 2026 » crée un biais fort que ni la règle ni la donnée n'éliminent complètement.
- **Les résultats varient d'une exécution à l'autre** : la règle 2 (requises/souhaitées), respectée en V2, ne l'est plus en V3 alors que ce prompt n'a pas changé. À température 0,3, une partie des différences entre versions vient du hasard du tirage, et pas seulement des correctifs.

**Conclusion générale** : instructions et données explicites **réduisent** les hallucinations (2 ❌ + 5 ⚠️ → 1 ❌ + 3 à 4 ⚠️), mais **aucune ne les supprime**. Pour une information sensible comme le statut d'un diplôme, il faut une **vérification après génération** (ou ne pas laisser le LLM en parler), plutôt que compter uniquement sur le prompt.

## 6. Limites de l'évaluation

- Une seule paire CV × offre, fictive.
- **Un seul tirage par version** à température 0,3 : les écarts entre V2 et V3 sont en partie aléatoires. Une évaluation solide demanderait plusieurs tirages par version (coûteux avec le quota gratuit d'environ 50 requêtes par jour).
- Vérification manuelle par une seule personne ; la frontière entre ⚠️ et ✅ reste subjective.

## 7. Perspectives (au moment des versions 1 à 3)

*La vérification automatique décrite ci-dessous a depuis été implémentée (`verification.py`) : voir la section 8.*

- **Vérification automatique après génération** (piste principale) : les tests montrent que ni les règles du prompt ni les données explicites ne garantissent l'absence d'hallucination. Une étape de contrôle **en code Python**, après la génération et avant l'affichage, rendrait la garantie indépendante du LLM :
  - comparer le texte généré aux données structurées : si `statut_diplome` vaut « non précisé », rechercher les expressions « en cours », « pas encore obtenu », « non obtenu » ; si l'offre ne mentionne ni stage, ni CDI, ni alternance, rechercher ces mots ;
  - vérifier que chaque compétence citée comme « requise » dans le texte figure bien dans `competences_requises` ;
  - en cas d'anomalie : soit l'**afficher comme avertissement** à côté du texte (0 appel supplémentaire), soit **régénérer une fois** avec un message précisant l'erreur (1 appel supplémentaire, comme pour le JSON invalide) ;
  - limite : une recherche de mots-clés ne détecte que les erreurs déjà connues ; une vérification plus générale (un second LLM « juge » qui confronte chaque phrase aux données) serait plus complète mais doublerait le nombre d'appels.
- Passer la température de rédaction à 0 pour réduire la variabilité, au prix d'un texte moins naturel.
- Reformuler le champ pour éviter l'ambiguïté de la synthèse : par exemple `"statut_diplome": "diplôme cité, statut (obtenu / en cours) non précisé"`.
- Évaluer sur plusieurs paires et plusieurs tirages par version.

## 8. Vérification automatique sur les 3 paires de démonstration (05/12/2026)

*Offre `offre_data_scientist_junior` ; CV `cv_test_data_scientist` (bonne adéquation, 81,4/100), `cv_junior_sans_experience`
(moyenne, 52,6/100), `cv_test_developpeur_web` (faible, 10,0/100). 6 textes générés (3 feedbacks + 3 synthèses, 6 appels),
puis relus par `verification.verifier_texte_genere` (0 appel) et vérifiés à la main face au CV et à l'offre.*

### Défauts trouvés à la relecture manuelle, détectés ou non par le vérificateur

| Texte | Défaut | Détecté automatiquement ? |
|---|---|---|
| Bonne — synthèse | « formation en cours » alors que le CV indique seulement « 2026 » | oui (règle 1 : statut du diplôme) |
| Moyenne — feedback | `score_plafonne: false` recopié tel quel (nom d'un champ des données) | oui (règle 5, ajoutée après ce cas) |
| Faible — feedback | « votre profil est similaire à celui recherché » alors que la partie profil vaut 19,9/100 | oui (règle 6, ajoutée après ce cas) |
| Faible — feedback | « aucune compétence requise n'est listée » : faux, elles sont listées mais aucune n'est couverte | **non** |
| Faible — feedback | « aptitude à la présentation des résultats » : déduction absente du CV | **non** |
| Bonne — feedback | conseil de mentionner « le nettoyage de jeux de données multi-sources », que le CV ne montre pas | **non** |
| Bonne — feedback | conseils inutiles : ajouter une section compétences et la durée de 6 mois, déjà présentes dans le CV | non (défaut de qualité, pas une invention) |

Les règles 5 et 6 ont été écrites **après** avoir vu ces défauts : leur détection ici ne prouve pas qu'elles
généraliseraient. Elles sont couvertes par des tests unitaires (`tests/test_verification.py`).

### Après régénération des deux feedbacks défectueux (2 appels, code corrigé)

- **Faible** : texte fidèle, aucune alerte. Le plafond est correctement expliqué (« couvertes à 0 %, ce qui fait plafonner le résultat »).
- **Moyenne** : plus de champ recopié, mais 1 nouvelle alerte : « Conseil d'afficher « Machine Learning » dans le CV, alors que
  le candidat ne l'a pas ». Cas **discutable** : le conseil (« présenter le projet de classification de tweets comme une mise en
  œuvre de modèles de Machine Learning ») est défendable, car une classification avec scikit-learn relève bien du Machine Learning ;
  mais le CV n'écrit pas le mot, et le matching le compte comme manquant. Le vérificateur est volontairement prudent : il
  préfère signaler un conseil défendable que laisser passer une compétence inventée.
- La synthèse « bonne » avec l'alerte diplôme est **conservée** pour montrer au jury la vérification automatique en action.

### Conclusion

**Les règles attrapent les erreurs de forme, pas les erreurs de raisonnement.** Un mot interdit, un nom de champ, un
pourcentage inventé, une compétence absente du CV ou un statut de diplôme supposé se détectent par une recherche dans le
texte. En revanche, une conclusion fausse tirée de données correctes (« aucune compétence n'est listée »), une qualité
déduite sans preuve (« aptitude à la présentation ») ou un conseil d'ajouter une expérience non vécue passent inaperçus :
il faudrait comprendre le sens de la phrase. Seul un second LLM « juge » (qui doublerait le nombre d'appels) ou une relecture
humaine peut les détecter. Le vérificateur reste utile comme filet de sécurité à 0 appel, pas comme garantie.
