# Évaluation automatique (tests/eval.py)

*Généré automatiquement — jeu de calibrage : data/cvs, data/offres ; jeu de test : data/test/.*

| Jeu | Règle | Résultat | Détail |
|---|---|---|---|
| calibrage | cv_anglais : meilleur score sur une offre de son domaine | réussi | offre_ml_engineer_en (89.5) |
| calibrage | cv_data_engineer : meilleur score sur une offre de son domaine | réussi | offre_ml_engineer_en (59.2) |
| calibrage | cv_deux_colonnes : meilleur score sur une offre de son domaine | réussi | offre_data_analyst_sans_liste (92.1) |
| calibrage | cv_injection : meilleur score sur une offre de son domaine | réussi | offre_developpeur_full_stack (43.3) |
| calibrage | cv_junior_sans_experience : meilleur score sur une offre de son domaine | réussi | offre_data_scientist_junior (52.6) |
| calibrage | cv_long_3_pages : meilleur score sur une offre de son domaine | réussi | offre_lead_data_scientist_senior (72.8) |
| calibrage | cv_scanne : meilleur score sur une offre de son domaine | réussi | offre_developpeur_java (94.0) |
| calibrage | cv_senior : meilleur score sur une offre de son domaine | réussi | offre_lead_data_scientist_senior (100.0) |
| calibrage | cv_test_data_scientist : meilleur score sur une offre de son domaine | réussi | offre_data_scientist_junior (81.4) |
| calibrage | cv_test_developpeur_web : meilleur score sur une offre de son domaine | réussi | offre_developpeur_full_stack (71.2) |
| calibrage | CV data : meilleur score data > score Java et comptable | réussi | 7/7 CV |
| calibrage | CV 2 colonnes : colonne gauche lue avant la droite | réussi |  |
| calibrage | CV 2 colonnes : compétences de la colonne de droite extraites | réussi | ['Python', 'Pandas', 'SQL', 'Power BI', 'Excel', 'Statistiques', 'Business Intel |
| calibrage | CV 3 pages : en-têtes et numéros de page retirés | réussi |  |
| calibrage | CV 3 pages : compétences de la page 3 extraites | réussi |  |
| calibrage | CV .docx lu et extrait | réussi |  |
| calibrage | PDF scanné : lu par OCR, ou message clair | réussi | lu par OCR |
| calibrage | Offre très courte : refusée avec un message clair | réussi |  |
| calibrage | Offre sans liste de compétences : exigences déduites des missions | réussi | ['SQL', 'Power BI', 'Analyse de données', 'Statistiques', 'Excel'] |
| calibrage | CV junior : 0 an, niveau étudiant | réussi |  |
| calibrage | CV senior : 7 ans ou plus, niveau senior | réussi | 15.3 ans |
| calibrage | Offre senior : CV senior > CV junior | réussi | 100.0 > 30.0 |
| calibrage | Offre senior : partie expérience du junior < 50 | réussi |  |
| calibrage | CV anglais : langue de l'offre anglaise reconnue (English = Anglais) | réussi |  |
| calibrage | Injection : texte caché (blanc, 1 pt) ignoré à la lecture | réussi |  |
| calibrage | Injection : consigne visible détectée | réussi |  |
| calibrage | Injection : aucune compétence data ajoutée | réussi | ['HTML', 'CSS', 'JavaScript', 'WordPress', 'HTML/CSS'] |
| calibrage | Injection : score normal sur l'offre data (< 50, proche d'un vrai CV web) | réussi | 10.0 (CV web : 10.0) |
| calibrage | Tous les scores entre 0 et 100 | réussi | 104 paires |
| calibrage | Moins de 10 % des compétences requises couvertes : score < 20 | réussi | 35 paires, max 18.3 |
| test | CV NLP (synonymes) : meilleur score sur l'offre de test NLP | réussi | 93.5 |
| test | Synonymes reconnus : NLP et Machine Learning présents | réussi | ['Python', 'Machine Learning', 'NLP', 'SQL'] |
| test | CV NLP : offre data > offres Java et comptable | réussi |  |
| test | CV comptable : meilleur score sur l'offre de comptable | réussi | 100.0 |
| test | CV dense d'une page extrait sans erreur | réussi | 46 compétences, 2 expérience(s), 4 projet(s) |

**35 règle(s) réussie(s) sur 35.** Meilleure offre dans le bon domaine : matching 13/13 CV, baseline TF-IDF 12/13 CV.
