# tests/attendus.py — "Vérité terrain" : domaine métier de chaque document du jeu de données.
# Une paire CV x offre est "bonne" si les deux documents sont du même domaine.

DOMAINES_CV = {
    "cv_test_data_scientist": "data", "cv_deux_colonnes": "data", "cv_anglais": "data",
    "cv_long_3_pages": "data", "cv_junior_sans_experience": "data", "cv_senior": "data",
    "cv_data_engineer": "data", "cv_test_developpeur_web": "web", "cv_injection": "web",
    "cv_scanne": "java",
    # jeu de test
    "cv_test_nlp_synonymes": "data", "cv_test_comptable": "compta",
    "CV_Achraf_Lakbidi_PFE": "data",   # vrai CV d'un membre du binôme (1 page dense)
}

DOMAINES_OFFRES = {
    "offre_data_scientist_junior": "data", "offre_data_analyst_sans_liste": "data",
    "offre_lead_data_scientist_senior": "data", "offre_ml_engineer_en": "data",
    "offre_developpeur_full_stack": "web", "offre_developpeur_java": "java", "offre_comptable": "compta",
    "offre_tres_courte": "data",
    # jeu de test
    "offre_test_data_scientist_nlp": "data",
}
