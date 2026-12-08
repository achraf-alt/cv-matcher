# synonymes.py — Normalisation des compétences et des langues (FR/EN, acronymes). N'appelle pas le LLM.
# Principe : chaque variante ("ML", "apprentissage automatique", "machine-learning") pointe vers un NOM CANONIQUE
# ("Machine Learning"). Deux compétences sont "la même" si elles ont le même nom canonique.

import re
import unicodedata

# Nom canonique -> variantes (en minuscules ; les accents et la ponctuation sont ignorés à la comparaison)
SYNONYMES = {
    "Machine Learning": ["ml", "apprentissage automatique", "apprentissage machine", "machine-learning",
                         "machine learning engineering"],
    "Deep Learning": ["dl", "apprentissage profond", "reseaux de neurones", "neural networks", "deep-learning"],
    "Intelligence Artificielle": ["ia", "ai", "artificial intelligence", "intelligence artificielle"],
    "NLP": ["natural language processing", "traitement automatique du langage", "traitement automatique des langues",
            "traitement automatique du langage naturel", "traitement du langage naturel", "tal", "tln"],
    "Computer Vision": ["vision par ordinateur", "vision artificielle"],
    "LLM": ["large language models", "large language model", "grands modeles de langage", "modeles de langage"],
    "Fine-tuning": ["fine tuning", "finetuning", "fine-tune", "fine tune", "ajustement fin"],
    "Statistiques": ["statistics", "statistique", "stats", "statistical analysis", "analyse statistique",
                     "analyses statistiques"],
    "Business Intelligence": ["bi", "informatique decisionnelle"],
    "Data Visualisation": ["dataviz", "data visualization", "data visualisation", "visualisation de donnees",
                           "visualisation"],
    "Python": ["python3", "python 3", "langage python"],
    "SQL": ["langage sql", "requetes sql"],
    "Scikit-learn": ["sklearn", "scikit learn", "scikitlearn"],
    "Pandas": [], "NumPy": [], "Matplotlib": [], "XGBoost": [], "TensorFlow": [], "Keras": [],
    "PyTorch": ["torch"],
    "Power BI": ["powerbi", "power-bi"],
    "Tableau": ["tableau software"],
    "Excel": ["microsoft excel", "ms excel", "excel avance"],
    "Spark": ["apache spark", "pyspark"],
    "Airflow": ["apache airflow"],
    "Docker": [], "Kubernetes": ["k8s"], "Git": [], "GitHub": [], "Linux": [],
    "MLOps": ["ml ops"],
    "Big Data": ["donnees massives"],
    "JavaScript": ["js", "javascript es6"],
    "TypeScript": ["ts"],
    "Node.js": ["node", "nodejs", "node js"],
    "React": ["reactjs", "react.js", "react js"],
    "HTML/CSS": ["html css", "html et css", "html5 css3"],
    "Java": [], "Spring Boot": ["spring", "springboot"],
    "API REST": ["rest api", "api restful", "restful api", "apis rest", "web services rest"],
    "CI/CD": ["ci cd", "integration continue", "continuous integration"],
    # Termes contenant "/" à ne JAMAIS découper (voir decouper)
    "PL/SQL": ["plsql", "pl sql"], "UI/UX": ["ui ux"], "TCP/IP": ["tcp ip"],
    "A/B Testing": ["ab testing", "a/b test", "ab test", "tests a/b"],
    # Data engineering
    "ETL": ["extract transform load", "extraction transformation chargement",
            "pipeline de donnees", "pipelines de donnees", "data pipeline", "data pipelines"],
    "ELT": ["extract load transform"],
    "S3": ["amazon s3", "aws s3"], "MinIO": [],
    "PostgreSQL": ["postgres"], "MongoDB": ["mongo"], "Jest": [],
    "Comptabilité générale": ["comptabilite", "comptabilite generale", "general accounting", "accounting"],
    "Fiscalité": ["fiscalite", "taxation", "tax"],
    "Sage": ["logiciel sage", "sage comptabilite"],
    "Gestion de projet": ["project management", "gestion de projets"],
}

LANGUES = {
    "Français": ["francais", "french"],
    "Anglais": ["anglais", "english"],
    "Arabe": ["arabe", "arabic"],
    "Espagnol": ["espagnol", "spanish"],
    "Allemand": ["allemand", "german"],
    "Amazigh": ["amazigh", "tamazight", "berbere"],
}


def cle(texte):
    """Forme de comparaison : minuscules, sans accents, ponctuation réduite ("Scikit-Learn " -> "scikit learn")."""
    texte = unicodedata.normalize("NFD", texte.lower())
    texte = "".join(c for c in texte if unicodedata.category(c) != "Mn")   # retire les accents
    texte = re.sub(r"[^a-z0-9+#./]+", " ", texte)                          # garde C++, C#, Node.js, CI/CD
    texte = re.sub(r"\s*/\s*", "/", texte)                                 # "html / css" -> "html/css"
    return texte.strip(" ./")


def _index(dictionnaire):
    """Index inversé : clé de chaque variante (et du nom canonique) -> nom canonique."""
    index = {}
    for canonique, variantes in dictionnaire.items():
        for variante in [canonique, *variantes]:
            index[cle(variante)] = canonique
            index[cle(variante).replace(" ", "")] = canonique   # "power bi" et "powerbi"
    return index


INDEX_COMPETENCES = _index(SYNONYMES)
INDEX_LANGUES = _index(LANGUES)

# Séparateurs de compétences composées : virgule, point-virgule, " et ", " and ", " & ", parenthèses
SEPARATEURS = re.compile(r"\s*(?:[,;()]|\s+et\s+|\s+and\s+|\s+&\s+)\s*", re.IGNORECASE)


def canonique(competence):
    """Nom canonique d'une compétence ("ML" -> "Machine Learning"), ou le texte d'origine nettoyé."""
    k = cle(competence)
    return INDEX_COMPETENCES.get(k) or INDEX_COMPETENCES.get(k.replace(" ", "")) or competence.strip(" .-")


def decouper(competence):
    """Découpe une compétence composée : "Python (Pandas, NumPy)" -> ["Python", "Pandas", "NumPy"].
    Une expression connue du dictionnaire n'est jamais découpée ("traitement automatique du langage")."""
    if cle(competence) in INDEX_COMPETENCES:
        return [competence]
    morceaux = []
    for morceau in SEPARATEURS.split(competence):
        if not morceau or not cle(morceau):
            continue
        # "/" : "ETL / ELT" -> "ETL", "ELT" ; mais un terme connu reste entier ("CI/CD", "HTML/CSS", "PL/SQL"),
        # et on ne découpe pas si une partie fait moins de 2 caractères ("A/B")
        parties = [p.strip() for p in morceau.split("/")]
        if (len(parties) > 1 and cle(morceau) not in INDEX_COMPETENCES
                and all(len(cle(p)) >= 2 for p in parties)):
            morceaux += parties
        else:
            morceaux.append(morceau)
    return morceaux


def normaliser_competences(liste):
    """Découpe, met au nom canonique et dédoublonne une liste de compétences (l'ordre est conservé)."""
    resultat, vus = [], set()
    for element in liste:
        for morceau in decouper(element):
            nom = canonique(morceau)
            k = cle(nom)
            if k and k not in vus:
                vus.add(k)
                resultat.append(nom)
    return resultat


def variantes_de(nom):
    """Toutes les formes connues d'une compétence (pour la retrouver dans un texte)."""
    canon = canonique(nom)
    return {cle(canon), cle(nom), *(cle(v) for v in SYNONYMES.get(canon, []))} - {""}


def present_dans_texte(nom, texte_cle):
    """Vrai si la compétence (ou l'un de ses synonymes) apparaît comme mot entier dans texte_cle (déjà passé par cle())."""
    if canonique(nom) == "Tableau":   # "tableau de bord" n'est pas le logiciel Tableau
        texte_cle = re.sub(r"tableaux? de bords?", " ", texte_cle)
    if canonique(nom) == "Business Intelligence":   # le "BI" de "Power BI" n'est pas la compétence BI
        texte_cle = re.sub(r"power ?bi", " ", texte_cle)
    for variante in variantes_de(nom):
        if len(variante) <= 1:
            continue
        if re.search(rf"(?<![a-z0-9]){re.escape(variante)}(?![a-z0-9])", texte_cle):
            return True
    return False


def normaliser_langues(liste):
    """["Anglais (B2)", "english", "Français courant"] -> ["Anglais", "Français"] (niveaux retirés, dédoublonné)."""
    resultat = []
    for element in liste:
        for mot in cle(element).split():
            nom = INDEX_LANGUES.get(mot)
            if nom and nom not in resultat:
                resultat.append(nom)
    return resultat


# --- Plan B (sans LLM) : recherche directe des termes connus dans un texte ---
def competences_dans_texte(texte):
    """Compétences du dictionnaire présentes dans le texte (nom canonique, ordre du dictionnaire).
    Limite : une compétence absente du dictionnaire n'est pas trouvée."""
    texte_cle = cle(texte)
    return [nom for nom in SYNONYMES if present_dans_texte(nom, texte_cle)]


def langues_dans_texte(texte):
    """Langues connues citées dans le texte ("English", "Arabe"...) -> noms canoniques."""
    return normaliser_langues([texte])
