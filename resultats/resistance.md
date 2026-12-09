# Test de résistance (tests/resistance.py)

*Généré automatiquement. Documents fictifs créés par `tests/creer_cas_resistance.py` (sauf le vrai CV). Feedback simulé sauf pour le vrai CV, pour économiser le quota ; les pannes du feedback sont testées par `tests/test_pannes_llm.py`.*

| Cas testé | Résultat | Plan B utilisé | Extraction (finish_reason, tokens) | Appels LLM | Durée |
|---|---|---|---|---|---|
| CV très dense (1 page, 621 mots) | score 78.3/100, 9 compétence(s) présente(s), feedback : simulé | non | CV stop (1702 tokens) | 0 | 6 s |
| CV de 5 pages | score 87.0/100, 9 compétence(s) présente(s), feedback : simulé | non | CV stop (1386 tokens) | 0 | 5 s |
| CV en arabe | score 63.7/100, 5 compétence(s) présente(s), feedback : simulé | non | CV stop (251 tokens) | 0 | 1 s |
| CV presque vide (6 mots) | score 17.6/100, 1 compétence(s) présente(s), feedback : simulé | non | CV stop (64 tokens) | 0 | 24 s |
| CV avec tableaux (PDF) | score 83.1/100, 8 compétence(s) présente(s), feedback : simulé | non | CV stop (381 tokens) | 0 | 1 s |
| PDF corrompu | refusé, message clair : « Le fichier « pdf_corrompu.pdf » est illisible ou endommagé. » | non | aucune (refusé à la lecture) | 0 | 0 s |
| Offre très longue (2 pages) | score 28.2/100, 3 compétence(s) présente(s), feedback : simulé | non | offre stop (442 tokens) | 0 | 1 s |
| Offre en anglais, jargon | score 22.3/100, 2 compétence(s) présente(s), feedback : simulé | non | offre stop (342 tokens) | 0 | 1 s |
| Vrai CV (1 page dense) | score 69.3/100, 9 compétence(s) présente(s), feedback : LLM | non | CV stop (881 tokens) | 0 | 4 s |
| Vrai CV, LLM en panne (429 simulé) | score 81.9/100, 9 compétence(s) présente(s), feedback : secours Python | oui : du CV, de l'offre, feedback | aucune (LLM en panne simulée) | 0 | 1 s |

**10 cas sur 10 sans plantage. Appels LLM réels : 0.**
