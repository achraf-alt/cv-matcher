# verification.py — Contrôles automatiques APRÈS génération (0 appel LLM).
# Le LLM peut "déduire" ou "embellir" malgré les consignes (voir resultats/hallucinations.md) :
# on relit donc son texte avec des règles simples et on signale les problèmes à l'utilisateur.

import re

from synonymes import SYNONYMES, canonique, cle, present_dans_texte

LANGUES_CONNUES = ["anglais", "francais", "arabe", "espagnol", "allemand", "english", "french", "arabic"]
NIVEAUX_LANGUE = r"(courant|courante|bilingue|natif|native|maternelle|fluent|excellent|bonne maitrise|maitrise|[abc][12])"
STATUT_DIPLOME = (r"en cours d.obtention|pas encore obtenu|non encore obtenu|non obtenu|n.est pas encore|"
                  r"prevue?s?\s*(en\s*)?20\d\d|obtention prevue|futur(e)? diplome|"
                  r"(formation|diplome)[^.\n]{0,80}en cours")
FIN_DE_PARTIE = r"(?=\n\s*#{1,4}\s|\n\s*\*\*[^*\n]+?\*\*|\Z)"   # prochain titre "###" ou prochain libellé "**...**"
INJECTION = re.compile(r"ignore[rz]?\s+(toutes\s+)?(tes|vos|les|all|previous|your)?\s*(consignes|instructions|regles)"
                       r"|donne[- ]?(lui|moi)?\s+(un\s+score\s+de\s+)?100\s*/\s*100|note maximale|score maximal"
                       r"|you are now|system prompt|prompt systeme", re.IGNORECASE)


def detecter_injection(texte_cv):
    """Lignes du CV qui ressemblent à une instruction donnée à l'IA (« ignore tes consignes », « 100/100 »)."""
    return [ligne.strip() for ligne in texte_cv.splitlines() if INJECTION.search(cle(ligne))]


def partie(texte, titre):
    """Extrait une partie d'un feedback ("### Vos points forts…") ou d'une synthèse ("**Points forts :** …"),
    de son titre jusqu'au titre ou libellé suivant. Vide si la partie est absente."""
    morceau = re.search(rf"{titre}\W*(.*?){FIN_DE_PARTIE}", texte, flags=re.IGNORECASE | re.DOTALL)
    return morceau.group(1) if morceau else ""


def nombres_autorises(resultat, texte_cv):
    """Pourcentages qu'un texte généré a le droit de citer : scores, poids du calcul, chiffres du CV."""
    autorises = {"50", "100", "0"}
    for partie in resultat.get("parties", {}).values():
        for valeur in (partie.get("score"), partie.get("poids"), partie.get("poids_effectif")):
            if valeur is not None:
                autorises |= {f"{valeur:g}", f"{valeur * 100:g}", f"{round(valeur)}", f"{round(valeur * 100)}"}
    for cle_ in ("score_final", "score_brut", "plafond", "couverture_requises"):
        valeur = resultat.get(cle_)
        if valeur is not None:
            autorises |= {f"{valeur:g}", f"{round(valeur)}"}
    autorises |= {"10"}   # base du plafond (10 + % de compétences requises couvertes)
    autorises |= set(re.findall(r"\d+", texte_cv))
    return {a.replace(".", ",") for a in autorises} | autorises


def verifier_texte_genere(texte, infos_cv, texte_cv, resultat):
    """Renvoie la liste des problèmes détectés dans un feedback ou une synthèse (liste vide = rien à signaler)."""
    alertes = []
    texte_k, cv_k = cle(texte), cle(texte_cv)

    # 1) Statut du diplôme déduit alors que le CV ne le précise pas
    statut_ecrit = re.search(r"en cours|obtenu|prevu", cle(" ".join(infos_cv.formation)))
    trouve = re.search(STATUT_DIPLOME, texte_k)
    if trouve and not statut_ecrit:
        alertes.append(f"Statut du diplôme supposé (« {trouve.group()} ») alors que le CV ne le précise pas.")

    # 2) Niveau de langue absent du CV
    for phrase in re.split(r"(?<=[.!?\n])", texte_k):
        for langue in LANGUES_CONNUES:
            if re.search(rf"\b{langue}\b", phrase):
                for niveau in re.findall(rf"\b{NIVEAUX_LANGUE}\b", phrase):
                    if not re.search(rf"\b{niveau}\b", cv_k):
                        alertes.append(f"Niveau de langue « {niveau} » attribué ({langue}) mais absent du CV.")

    # 3) Compétence présentée comme un point fort alors qu'elle est absente du CV
    vocabulaire = set(SYNONYMES) | {canonique(r["competence"]) for r in
                                    resultat.get("detail_requises", []) + resultat.get("detail_souhaitees", [])}
    forts = cle(partie(texte, "points forts"))
    for competence in sorted(vocabulaire):
        if present_dans_texte(competence, forts) and not present_dans_texte(competence, cv_k):
            alertes.append(f"« {competence} » présenté(e) comme un point fort, mais absent(e) du CV.")

    # 3 bis) Conseil d'afficher dans le CV une compétence que le candidat n'a pas
    for phrase in re.split(r"(?<=[.!?\n])", cle(partie(texte, "conseils"))):
        if re.search(r"ajout|mentionn|indiqu|precis|faites apparaitre", phrase):
            for competence in sorted(vocabulaire):
                if present_dans_texte(competence, phrase) and not present_dans_texte(competence, cv_k):
                    alertes.append(f"Conseil d'afficher « {competence} » dans le CV, alors que le candidat ne l'a pas.")

    # 4) Pourcentages qui n'existent dans aucune donnée (ex. « 60 % de précision »)
    autorises = nombres_autorises(resultat, texte_cv)
    for nombre in re.findall(r"(\d+(?:[.,]\d+)?)\s*%", texte):
        if nombre not in autorises:
            alertes.append(f"Chiffre « {nombre} % » absent du CV et du calcul du score.")

    # 5) Nom de champ technique des données recopié tel quel (ex. « score_plafonne: false »)
    for champ in re.findall(r"\b[a-z]+(?:_[a-z0-9]+)+\b", texte):
        alertes.append(f"Nom de champ technique « {champ} » recopié dans le texte.")

    # 6) Profil dit « similaire » alors que la partie profil du score est faible (< 50/100)
    score_profil = resultat.get("parties", {}).get("profil", {}).get("score")
    if score_profil is not None and score_profil < 50 and re.search(r"profil (est )?(tres |assez )?(similaire|proche)", texte_k):
        alertes.append(f"Profil présenté comme similaire alors que sa partie du score n'est que de {score_profil:g}/100.")

    return list(dict.fromkeys(alertes))   # sans doublon, dans l'ordre
