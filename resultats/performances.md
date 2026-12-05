# Performances : temps d'analyse avant / après optimisation

*Date : 02/12/2026 — modèle : `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` (OpenRouter, gratuit).*
*Paire mesurée : `cv_test_data_scientist` × `offre_data_scientist_junior`, sans cache. **Un seul tirage par configuration** : les temps d'un modèle gratuit varient d'un appel à l'autre.*

## 1. Où perdait-on du temps ?

Nemotron est un modèle *reasoning* : avant d'écrire sa réponse, il produit une « réflexion » interne invisible. Avant optimisation, cette réflexion représentait l'essentiel du temps : **57 s d'attente avant le premier mot du feedback**. La lecture du PDF (0,01 s) et le matching par embeddings (0,6-0,8 s) sont négligeables.

## 2. Optimisations appliquées

| Optimisation | Détail |
|---|---|
| Extractions en parallèle | `extraire_cv_et_offre()` (ThreadPoolExecutor) : CV et offre sont extraits en même temps |
| Réflexion coupée pour l'extraction | `extra_body={"reasoning": {"enabled": False}}` + `max_tokens=800` |
| Réflexion réduite pour la rédaction | `extra_body={"reasoning": {"effort": "low"}}`, **sans** `max_tokens` |
| Progression visible | carte « Étape n sur 4 » (candidat), `gr.Progress` (recruteur) |

## 3. Temps par étape

| Étape | Avant | Après (réglage retenu) |
|---|---|---|
| Lecture du PDF | 0,01 s | 0,01 s |
| Extraction du CV | 15,45 s | 3,38 s |
| Extraction de l'offre | 6,90 s | 2,12 s |
| Extractions (temps réel, en série → en parallèle) | 22,35 s | **3,39 s** |
| Matching (embeddings) | 0,64 s | 0,75 s |
| Feedback : premier mot affiché | 56,76 s | **14,65 s** |
| Feedback : texte complet | 62,00 s | 26,17 s |
| **Total** | **85,0 s** | **≈ 30,3 s** |
| Chargement du modèle e5 (une fois, au démarrage) | 26,6 s | 26,6 s |

Mesures « après » : extractions et matching dans l'application (journal `[temps]` du serveur), feedback avec réflexion « low » (banc d'essai). Une analyse déjà en cache ne coûte que la lecture et le matching (< 1 s).

## 4. Qualité : configurations testées

| Configuration | Temps total | Qualité |
|---|---|---|
| Avant (réflexion par défaut, en série) | 85,0 s | référence |
| Réflexion `effort: low` + `max_tokens=800` pour l'extraction | échec | la réflexion consomme le budget de tokens : JSON coupé, 2 essais invalides |
| Réflexion coupée partout (`enabled: false`) | 9,8 à 11,6 s | extraction du CV **identique** à la référence, même score (68,0) ; **mais feedback infidèle** : chiffre inventé (« 60 % de précision »), compétences absentes à « mentionner », intitulé de poste inventé |
| **Retenu** : extraction sans réflexion + rédaction en réflexion `low` | ≈ 30 s | extraction identique ; feedback sans invention constatée (351 mots, 4 sections) |
| `google/gemma-4-26b-a4b-it:free` (non reasoning) | non mesuré | refusé deux fois (erreur 429 : fournisseur gratuit saturé) |

**Conclusion** : la réflexion du modèle est inutile pour recopier des informations en JSON (extraction), mais elle protège contre les inventions lors de la rédaction. La réduire (`low`) plutôt que la couper garde un feedback fidèle tout en divisant par 4 l'attente du premier mot.

## 5. Limites

- Un seul tirage par configuration ; la charge des serveurs gratuits d'OpenRouter fait varier les temps.
- Le paramètre `reasoning` est propre à OpenRouter et aux modèles qui le prennent en charge.
- `max_tokens` n'est sûr qu'**sans** réflexion : avec réflexion, les tokens de réflexion comptent dans la limite.
