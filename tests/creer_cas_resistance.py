# tests/creer_cas_resistance.py — Génère les documents « difficiles » du test de résistance (tous FICTIFS)
# dans data/test/resistance/. 0 appel LLM.   Lancer depuis la racine :  python tests/creer_cas_resistance.py
import random
from pathlib import Path

import pymupdf

DOSSIER = Path(__file__).resolve().parent.parent / "data/test/resistance"
A4 = pymupdf.paper_rect("a4")


def pdf_texte(chemin, pages, taille):
    """Un PDF dont chaque page est un bloc de texte ; s'arrête avec une erreur si le texte déborde."""
    doc = pymupdf.open()
    for texte in pages:
        page = doc.new_page(width=A4.width, height=A4.height)
        reste = page.insert_textbox(pymupdf.Rect(28, 28, A4.width - 28, A4.height - 28), texte,
                                    fontsize=taille, fontname="helv")
        assert reste >= 0, f"{chemin.name} : texte trop long pour la page ({reste:.0f})"
    doc.save(chemin)


# ---------------------------------------------------------------- CV très dense, une page
def cv_dense():
    experiences = [
        ("Data Engineer (alternance)", "Banque fictive Atlas", "Sept. 2025 - présent",
         ["Pipelines d'ingestion batch et streaming avec Apache Spark, Kafka et Airflow sur AWS (S3, Glue, Redshift)",
          "Modélisation en étoile et tests de qualité des données avec dbt et Great Expectations",
          "Réduction de 40 % du temps de traitement nocturne par partitionnement et optimisation des jointures"]),
        ("Stagiaire Machine Learning", "Assurance fictive Nova", "Févr. 2025 - Août 2025",
         ["Détection de fraude avec XGBoost et LightGBM, suivi des expériences avec MLflow",
          "API de scoring en FastAPI conteneurisée avec Docker et déployée sur Kubernetes",
          "Tableaux de bord de suivi des modèles dans Power BI"]),
        ("Stagiaire Data Analyst", "Distributeur fictif Medina", "Juil. 2024 - Sept. 2024",
         ["Requêtes SQL avancées sur PostgreSQL, automatisation de rapports en Python (Pandas)",
          "Segmentation clients par K-means et analyse RFM"]),
        ("Assistant de recherche", "Laboratoire fictif LIA", "Janv. 2024 - Juin 2024",
         ["Classification de textes en arabe et en français avec des modèles Transformers (Hugging Face)",
          "Rédaction d'un article sur le fine-tuning de BERT multilingue"]),
        ("Développeur freelance", "Clients fictifs (PME)", "Sept. 2023 - Déc. 2023",
         ["Sites et tableaux de bord pour trois PME : React, Node.js, PostgreSQL, déploiement sur Azure",
          "Scripts d'automatisation en Python et Bash, intégration continue avec GitHub Actions",
          "Estimation des charges, rédaction des spécifications et démonstrations aux clients"]),
        ("Stagiaire développeur", "Opérateur télécom fictif", "Juil. 2023 - Août 2023",
         ["Outil interne de suivi des incidents en Java (Spring Boot) et MySQL",
          "Tests unitaires avec JUnit et revue de code dans GitLab",
          "Rédaction de la documentation utilisateur et formation de 15 agents"]),
    ]
    projets = [
        "Assistant RAG sur documents internes : LangChain, base vectorielle FAISS, évaluation des réponses",
        "Prévision de la demande électrique : séries temporelles avec Prophet et LSTM (TensorFlow)",
        "Plateforme de données temps réel : Kafka, Spark Structured Streaming, Grafana",
        "Détection d'objets sur images de drones : PyTorch, YOLOv8, OpenCV",
        "Application web de suivi de budget : React, Node.js, MongoDB",
        "Chatbot de support client : NLP, spaCy, classification d'intentions",
        "Recommandation de produits : filtrage collaboratif, Spark MLlib, évaluation hors ligne et A/B test",
        "Tableau de bord RH : Power BI, DAX, modèle de données en étoile sur SQL Server",
    ]
    lignes = ["Karim ALAOUI (CV fictif de test - très dense)",
              "Élève ingénieur Data Engineer & IA - Recherche stage PFE de 6 mois",
              "karim.alaoui@exemple.com - 06 00 00 00 00 - Casablanca - github.com/exemple - linkedin.com/in/exemple",
              "", "PROFIL",
              "Élève ingénieur en dernière année, double compétence data engineering et machine learning, "
              "4 expériences en entreprise et en laboratoire, à l'aise avec le cloud, l'industrialisation des modèles "
              "et la communication avec les équipes métier.",
              "", "COMPÉTENCES TECHNIQUES",
              "Langages : Python, SQL, Scala, Java, R, Bash, JavaScript",
              "Data engineering : Apache Spark, Kafka, Airflow, dbt, Hadoop, Hive, Great Expectations, ETL, Data Warehouse",
              "Machine Learning : Scikit-learn, XGBoost, LightGBM, TensorFlow, PyTorch, Keras, Hugging Face, NLP, "
              "Computer Vision, séries temporelles, MLOps, MLflow",
              "Bases de données : PostgreSQL, MySQL, MongoDB, Cassandra, Redis, Elasticsearch",
              "Cloud et DevOps : AWS (S3, Glue, Redshift, Lambda), Azure, GCP, Docker, Kubernetes, Terraform, Git, CI/CD, Linux",
              "Visualisation : Power BI, Tableau, Matplotlib, Seaborn, Grafana, Streamlit",
              "", "EXPÉRIENCES"]
    for poste, entreprise, dates, puces in experiences:
        lignes.append(f"{poste} - {entreprise} - {dates}")
        lignes += [f"- {p}" for p in puces]
    lignes += ["", "PROJETS"] + [f"- {p}" for p in projets]
    lignes += ["", "FORMATION",
               "Cycle ingénieur Data Engineering & IA - École fictive d'ingénieurs - 2022 - 2027",
               "Classes préparatoires MP - Lycée fictif - 2020 - 2022",
               "Baccalauréat sciences mathématiques, mention très bien - 2020",
               "", "CERTIFICATIONS",
               "AWS Certified Cloud Practitioner (2025) - Databricks Lakehouse Fundamentals (2025) - "
               "TensorFlow Developer (2024) - Scrum Fundamentals (2024)",
               "", "LANGUES", "Arabe (langue maternelle), Français (C1), Anglais (B2), Espagnol (A2)",
               "", "SAVOIR-ÊTRE", "Rigueur, autonomie, travail en équipe, communication, curiosité",
               "", "ACTIVITÉS", "Président du club IA de l'école, hackathons (2e place Hackathon fictif 2024), course à pied"]
    pdf_texte(DOSSIER / "cv_tres_dense_1page.pdf", ["\n".join(lignes)], taille=6.6)


# ---------------------------------------------------------------- CV de 5 pages
def cv_5_pages():
    entreprises = ["Télécom fictive", "Banque fictive", "Start-up fictive", "Industriel fictif", "Cabinet fictif",
                   "Hôpital fictif", "Assureur fictif", "Retail fictif"]
    techno = [["Python", "Pandas", "SQL"], ["Spark", "Airflow", "AWS"], ["TensorFlow", "Keras", "Docker"],
              ["Power BI", "Excel", "DAX"], ["PyTorch", "NLP", "Hugging Face"], ["R", "Statistiques", "Shiny"],
              ["Kubernetes", "MLflow", "Git"], ["Scikit-learn", "XGBoost", "FastAPI"]]
    paragraphe = ("Dans ce poste, j'ai travaillé avec les équipes métier pour comprendre les besoins, collecter et "
                  "nettoyer les données, construire des indicateurs, puis présenter les résultats lors de comités "
                  "mensuels. J'ai documenté les traitements, formé les utilisateurs et assuré la maintenance des "
                  "outils mis en place. ")
    pages = []
    entete = "Nadia BERRADA (CV fictif de test - 5 pages) - Data Scientist confirmée - nadia@exemple.com\n\n"
    contenu = [entete + "RÉSUMÉ\n" + ("Data scientist avec huit ans d'expérience dans des secteurs variés. " * 6) + "\n"]
    for i, (entreprise, outils) in enumerate(zip(entreprises, techno)):
        annee = 2017 + i
        contenu.append(f"\nEXPÉRIENCE {i + 1} : Data Scientist - {entreprise} - Janvier {annee} - Décembre {annee}\n"
                       + paragraphe * 3 + f"\nOutils : {', '.join(outils)}.\n")
    contenu.append("\nPUBLICATIONS ET CONFÉRENCES\n" + "".join(
        f"- Article fictif n°{k} sur l'apprentissage automatique appliqué, conférence fictive {2018 + k}.\n" for k in range(12)))
    contenu.append("\nFORMATION\nDoctorat en statistiques - Université fictive - 2016\n"
                   "Master Data Science - Université fictive - 2013\n\nLANGUES\nFrançais, Anglais (C1), Arabe\n")
    # Répartition sur 5 pages (environ 2 blocs par page)
    for k in range(5):
        pages.append("".join(contenu[k * 2:(k + 1) * 2 + (1 if k == 4 else 0)]) or "Annexes : références sur demande.")
    pdf_texte(DOSSIER / "cv_5_pages.pdf", pages, taille=10)


# ---------------------------------------------------------------- CV en arabe (noms d'outils en latin)
def cv_arabe():
    html = """<div dir="rtl" style="font-size:13px; line-height:1.6">
<p><b>سارة بنعلي</b> (سيرة ذاتية وهمية للاختبار)</p>
<p>عالمة بيانات مبتدئة</p>
<p><b>المهارات</b> : Python، SQL، Pandas، Scikit-learn، Power BI، التعلم الآلي، معالجة اللغات الطبيعية</p>
<p><b>الخبرة المهنية</b> : متدربة في علم البيانات - شركة وهمية (6 أشهر، 2024) : التنبؤ بفقدان العملاء باستخدام XGBoost</p>
<p><b>المشاريع</b> : تصنيف التغريدات حسب المشاعر باستخدام Scikit-learn</p>
<p><b>التكوين</b> : ماستر في علوم البيانات - جامعة وهمية - 2025</p>
<p><b>اللغات</b> : العربية، الفرنسية، الإنجليزية</p>
</div>"""
    doc = pymupdf.open()
    page = doc.new_page(width=A4.width, height=A4.height)
    page.insert_htmlbox(pymupdf.Rect(40, 40, A4.width - 40, A4.height - 40), html)
    doc.save(DOSSIER / "cv_arabe.pdf")


# ---------------------------------------------------------------- CV presque vide
def cv_presque_vide():
    pdf_texte(DOSSIER / "cv_presque_vide.pdf", ["Yassine FICTIF\nÉtudiant\nCompétences : Python"], taille=12)


# ---------------------------------------------------------------- PDF corrompu
def pdf_corrompu():
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "CV fictif qui sera abîmé", fontsize=12)
    octets = bytearray(doc.tobytes())
    random.seed(0)
    milieu = len(octets) // 3
    octets[milieu:] = bytes(random.randrange(256) for _ in range(len(octets) - milieu))   # fin du fichier détruite
    (DOSSIER / "pdf_corrompu.pdf").write_bytes(bytes(octets[: len(octets) * 2 // 3]))


# ---------------------------------------------------------------- CV avec tableaux (PDF, grille dessinée)
def cv_tableaux():
    doc = pymupdf.open()
    page = doc.new_page(width=A4.width, height=A4.height)
    page.insert_text((40, 50), "Omar TAZI (CV fictif de test - tableaux)", fontsize=14)
    page.insert_text((40, 70), "Développeur Data / BI", fontsize=11)

    def tableau(y, titre, entetes, lignes, largeurs):
        page.insert_text((40, y), titre, fontsize=11)
        y += 8
        for ligne in [entetes] + lignes:
            hauteur = 34
            x = 40
            for texte, largeur in zip(ligne, largeurs):
                rect = pymupdf.Rect(x, y, x + largeur, y + hauteur)
                page.draw_rect(rect, color=(0.4, 0.4, 0.4), width=0.6)
                page.insert_textbox(rect + (4, 3, -4, -3), texte, fontsize=8.5, fontname="helv")
                x += largeur
            y += hauteur
        return y + 20

    y = tableau(100, "EXPÉRIENCES", ["Période", "Poste et entreprise", "Réalisations"],
                [["2023 - 2025", "Développeur BI - Groupe fictif", "Tableaux de bord Power BI, modèles DAX, entrepôt SQL Server"],
                 ["2021 - 2023", "Analyste data - PME fictive", "Rapports automatisés en Python (Pandas), requêtes SQL"],
                 ["2021 (6 mois)", "Stagiaire - Agence fictive", "Nettoyage de données Excel, scripts VBA"]],
                [90, 170, 255])
    y = tableau(y, "COMPÉTENCES", ["Catégorie", "Outils", "Niveau"],
                [["Langages", "Python, SQL, DAX, VBA", "Avancé"],
                 ["Visualisation", "Power BI, Tableau, Excel", "Avancé"],
                 ["Data", "SQL Server, PostgreSQL, ETL, Talend", "Intermédiaire"],
                 ["Machine Learning", "Scikit-learn, Statistiques", "Notions"]],
                [120, 260, 135])
    tableau(y, "FORMATION ET LANGUES", ["Année", "Diplôme / langue", "Établissement / niveau"],
            [["2021", "Master Business Intelligence", "Université fictive"],
             ["Langues", "Français, Anglais", "Courant, B2"]],
            [90, 220, 205])
    doc.save(DOSSIER / "cv_tableaux.pdf")


# ---------------------------------------------------------------- Offre très longue (2 pages)
def offre_longue():
    blocs = [
        "Offre d'emploi fictive (test) - Data Engineer confirmé(e) - Groupe fictif DataSphere, Rabat",
        "\nÀ PROPOS DE NOUS\n" + ("DataSphere est un groupe fictif spécialisé dans les services numériques pour la banque, "
                                 "l'assurance et la distribution, présent dans quatre pays et comptant plus de 900 "
                                 "collaborateurs. Notre pôle Data accompagne les clients de la stratégie à la mise en "
                                 "production. ") * 3,
        "\nCONTEXTE DU POSTE\n" + ("Dans le cadre de la modernisation de la plateforme de données d'un grand client, nous "
                                   "renforçons l'équipe avec un ou une Data Engineer. Le projet comprend la migration "
                                   "d'un entrepôt historique vers le cloud et la mise en place de flux temps réel. ") * 3,
        "\nVOS MISSIONS\n" + "\n".join(f"- {m}" for m in [
            "Concevoir et développer des pipelines de données batch et temps réel",
            "Migrer les traitements existants vers une architecture cloud (AWS)",
            "Industrialiser les flux avec Airflow et les déployer via des chaînes CI/CD",
            "Modéliser les données pour l'entrepôt et les usages analytiques",
            "Mettre en place des contrôles de qualité et de supervision des données",
            "Optimiser les performances des traitements Spark",
            "Rédiger la documentation technique et les dossiers d'exploitation",
            "Participer aux rituels agiles (Scrum) et aux revues de code",
            "Accompagner les data scientists dans la mise en production des modèles",
            "Assurer une veille technologique sur l'écosystème data",
            "Contribuer aux réponses aux appels d'offres sur la partie technique",
            "Former les profils juniors de l'équipe"]),
        "\nCOMPÉTENCES REQUISES\n- Python et SQL avancés\n- Apache Spark\n- Airflow\n- AWS (S3, Glue, Redshift)\n"
        "- Docker\n- Git et CI/CD",
        "\nCOMPÉTENCES SOUHAITÉES\n- Kafka\n- Terraform\n- dbt\n- Kubernetes\n- Power BI",
        "\nPROFIL RECHERCHÉ\nDiplôme d'ingénieur ou Master en informatique ou data. Au moins 3 ans d'expérience en "
        "data engineering. Français courant et anglais professionnel. " + ("Vous êtes rigoureux, autonome et à "
                                                                           "l'aise pour communiquer. ") * 2,
        "\nCE QUE NOUS OFFRONS\n" + ("Télétravail partiel, mutuelle, formations certifiantes, plan de carrière, "
                                     "prime annuelle, environnement international et projets variés. ") * 4,
        "\nPROCESSUS DE RECRUTEMENT\n" + ("Un premier échange avec les ressources humaines, un entretien technique "
                                          "avec un étude de cas, puis une rencontre avec le manager. ") * 3,
        "\nENGAGEMENTS\n" + ("Nous étudions toutes les candidatures sans distinction et veillons à l'égalité des "
                             "chances tout au long du processus. ") * 4,
    ]
    (DOSSIER / "offre_tres_longue.txt").write_text("\n".join(blocs), encoding="utf-8")


# ---------------------------------------------------------------- Offre en anglais, beaucoup de jargon
def offre_jargon():
    (DOSSIER / "offre_anglais_jargon.txt").write_text("""Fictional job ad (test) - Senior MLE / MLOps, fast-growing scale-up (remote-first)

We're looking for a rockstar MLE to own the E2E ML lifecycle, from POC to prod, and ship models at scale.

What you'll do:
- Own feature pipelines, the feature store and the model registry; drive our MLOps maturity (CI/CD/CT)
- Ship low-latency inference services (p99 < 50 ms) on k8s with autoscaling and canary rollouts
- Build RAG and LLM-powered features: embeddings, vector DBs, prompt eval harnesses, guardrails
- Run A/B tests and monitor drift, SLOs and on-call for the ML platform
- Partner with DS, DE and PMs in a cross-functional squad; mentor juniors

Must-haves:
- 5+ years of experience in ML engineering
- Strong Python, PyTorch, SQL
- Docker, Kubernetes, Terraform (IaC)
- MLflow or similar experiment tracking, Airflow
- Cloud: GCP or AWS

Nice to have:
- LLMOps, LangChain, Hugging Face
- Kafka, Spark
- Go or Rust

Fluent English required. Competitive comp + equity, WFH budget, 30 days PTO.
""", encoding="utf-8")


if __name__ == "__main__":
    DOSSIER.mkdir(parents=True, exist_ok=True)
    for fonction in (cv_dense, cv_5_pages, cv_arabe, cv_presque_vide, pdf_corrompu, cv_tableaux, offre_longue, offre_jargon):
        fonction()
    for f in sorted(DOSSIER.iterdir()):
        print(f"{f.name:<28} {f.stat().st_size:>8} octets")
