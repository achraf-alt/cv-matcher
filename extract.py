# extract.py — Lecture des documents (PDF, DOCX, TXT) et nettoyage du texte. N'appelle pas le LLM.

import html
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pymupdf

TAILLE_MAX_OCTETS = 10 * 1024 * 1024   # 10 Mo
MIN_CARACTERES = 100                    # en dessous : probablement un PDF scanné (image sans texte)
MIN_MOTS_OFFRE = 30                     # une offre plus courte est refusée
MIN_MOTS_CV = 5                         # CV plus court : rien à analyser (fichier vide ou image non lisible)
FORMATS_ACCEPTES = {".pdf", ".docx", ".txt"}
OCR_PAGES_MAX = 3                       # l'OCR est lent : on se limite aux 3 premières pages
TAILLE_TEXTE_INVISIBLE = 3              # police plus petite que 3 pt : texte considéré comme caché


class ErreurLecture(Exception):
    """Erreur de lecture avec un message clair en français, affichable tel quel à l'utilisateur."""


# ======================================================================
# Nettoyage du texte
# ======================================================================

CARACTERES_INVISIBLES = re.compile(r"[­​-‏⁠﻿]")  # trait d'union conditionnel, espaces de largeur nulle...
PUCES = re.compile(r"^[ \t]*[•●▪■◦‣∙○◆➢➤►✓✔*–-]+[ \t]*", re.MULTILINE)
CESURE = re.compile(r"(\w)-[ \t]*\n[ \t]*([a-zà-ÿ])")                    # "dévelop-\npement" -> "développement"
EMOJIS = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿️]")
PAGINATION = re.compile(r"^(page\s*)?\d+\s*(/|sur|of)\s*\d+$|^page\s*\d+$", re.IGNORECASE)


def nettoyer_texte(texte):
    """Ligatures, caractères invisibles, emojis, césures, puces, espaces et lignes vides en trop."""
    texte = unicodedata.normalize("NFKC", texte)   # ligatures (ﬁ -> fi, ﬂ -> fl), espaces insécables -> espaces
    texte = CARACTERES_INVISIBLES.sub("", texte)
    # Caractères de contrôle (ex. \x00 : virgule arabe mal décodée dans certains PDF) -> espace
    texte = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", texte)
    texte = CESURE.sub(r"\1\2", texte)
    texte = PUCES.sub("- ", texte)                 # toutes les puces deviennent "- " (avant les emojis : ➤ en fait partie)
    texte = EMOJIS.sub("", texte)
    lignes = [re.sub(r"[ \t]+", " ", ligne).strip() for ligne in texte.splitlines()]
    texte = "\n".join(lignes)
    texte = re.sub(r"\n{3,}", "\n\n", texte)       # au maximum une ligne vide
    return texte.strip()


def retirer_entetes_pieds(pages):
    """Retire les en-têtes / pieds de page répétés et les numéros de page.
    On ne regarde que les 2 premières et 2 dernières lignes de chaque page, pour ne jamais
    supprimer du contenu (ex. une compétence qui apparaîtrait sur deux pages)."""
    lignes_par_page = [[l.strip() for l in page.splitlines() if l.strip()] for page in pages]
    bords = Counter()
    for lignes in lignes_par_page:
        bords.update(set(lignes[:2] + lignes[-2:]))
    seuil = max(2, math.ceil(0.6 * len(pages)))
    repetees = {l for l, n in bords.items() if n >= seuil and len(l) <= 100} if len(pages) >= 2 else set()

    resultat = []
    for lignes in lignes_par_page:
        n = len(lignes)
        positions_bord = set(range(min(2, n))) | set(range(max(0, n - 2), n))  # par POSITION, pas par texte
        resultat.append("\n".join(l for i, l in enumerate(lignes)
                                  if not (i in positions_bord and (l in repetees or PAGINATION.match(l)))))
    return resultat


# ======================================================================
# PDF : ordre de lecture (colonnes) et texte caché
# ======================================================================

def blocs_visibles(page):
    """Blocs de texte de la page, sans le texte invisible (blanc, ou police minuscule).
    Défense contre les instructions cachées dans un CV ("ignore tes consignes...")."""
    blocs = []
    for bloc in page.get_text("dict", sort=True)["blocks"]:
        if bloc.get("type") != 0:          # 0 = bloc de texte (1 = image)
            continue
        lignes = []
        for ligne in bloc["lines"]:
            morceaux = [s["text"] for s in ligne["spans"]
                        if s["color"] != 0xFFFFFF and s["size"] >= TAILLE_TEXTE_INVISIBLE]
            if "".join(morceaux).strip():
                lignes.append("".join(morceaux))
        if lignes:
            blocs.append((bloc["bbox"], "\n".join(lignes)))
    return blocs


def texte_page(page):
    """Texte d'une page dans l'ordre de lecture, colonne par colonne si la page a 2 colonnes."""
    blocs = blocs_visibles(page)              # déjà triés de haut en bas
    milieu = page.rect.width / 2
    gauche = [b for b in blocs if b[0][2] <= milieu + 5]    # bloc entièrement à gauche du milieu
    droite = [b for b in blocs if b[0][0] >= milieu - 5]    # bloc entièrement à droite du milieu
    texte_droite = sum(len(b[1]) for b in droite)
    texte_total = sum(len(b[1]) for b in blocs) or 1
    # 2 colonnes seulement s'il y a un vrai contenu à droite (pas juste des dates alignées à droite)
    if len(gauche) < 2 or len(droite) < 2 or texte_droite < 0.15 * texte_total:
        return "\n".join(b[1] for b in blocs)

    # Les blocs pleine largeur (nom, bandeau...) séparent des sections lues colonne gauche puis droite
    ordre, col_gauche, col_droite = [], [], []
    for bloc in blocs:
        if bloc in gauche:
            col_gauche.append(bloc)
        elif bloc in droite:
            col_droite.append(bloc)
        else:
            ordre += col_gauche + col_droite + [bloc]
            col_gauche, col_droite = [], []
    ordre += col_gauche + col_droite
    return "\n".join(b[1] for b in ordre)


def extraire_texte_pdf(chemin):
    """Lit un PDF et renvoie son texte nettoyé (ordre de lecture, sans en-têtes répétés)."""
    with pymupdf.open(chemin) as doc:
        pages = [texte_page(page) for page in doc]
    return nettoyer_texte("\n".join(retirer_entetes_pieds(pages)))


_lecteur_ocr = None  # le modèle OCR est lourd : chargé une seule fois, au premier besoin


def ocr_pdf(chemin):
    """Lit un PDF scanné avec easyocr (français + anglais). Renvoie "" si l'OCR est impossible."""
    global _lecteur_ocr
    try:
        import easyocr  # import ici : l'OCR est optionnel et lent à charger
        if _lecteur_ocr is None:
            _lecteur_ocr = easyocr.Reader(["fr", "en"], gpu=False, verbose=False)
        morceaux = []
        with pymupdf.open(chemin) as doc:
            for page in list(doc)[:OCR_PAGES_MAX]:
                image = page.get_pixmap(dpi=200).tobytes("png")
                morceaux += _lecteur_ocr.readtext(image, detail=0, paragraph=True)
        return "\n".join(morceaux)
    except Exception as erreur:  # easyocr absent, modèle non téléchargeable hors ligne...
        print(f"OCR impossible : {erreur}")
        return ""


# ======================================================================
# Autres formats
# ======================================================================

def lire_docx(chemin):
    """Texte d'un fichier Word, paragraphes et tableaux dans l'ordre où ils apparaissent."""
    import docx  # bibliothèque python-docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = docx.Document(chemin)
    lignes = []
    for element in document.element.body.iterchildren():   # parcours du document dans l'ordre
        if element.tag.endswith("}p"):                       # paragraphe
            lignes.append(Paragraph(element, document).text)
        elif element.tag.endswith("}tbl"):                   # tableau : une ligne par rangée
            for rangee in Table(element, document).rows:
                lignes.append(" | ".join(cellule.text for cellule in rangee.cells))
    return nettoyer_texte("\n".join(lignes))


def lire_txt(chemin):
    """Texte brut ; essaie l'UTF-8 puis l'encodage Windows (cp1252)."""
    donnees = Path(chemin).read_bytes()
    for encodage in ("utf-8-sig", "cp1252"):
        try:
            return nettoyer_texte(donnees.decode(encodage))
        except UnicodeDecodeError:
            continue
    raise ErreurLecture("Encodage du fichier texte non reconnu.")


# ======================================================================
# Point d'entrée : lecture de n'importe quel document
# ======================================================================

def lire_document(chemin, ocr=True):
    """Lit un CV (PDF, DOCX ou TXT) et renvoie son texte nettoyé.
    Lève ErreurLecture avec un message clair si le fichier ne convient pas."""
    chemin = Path(chemin)
    nom = chemin.name
    if not chemin.exists():
        raise ErreurLecture(f"Fichier introuvable : « {nom} ».")
    if chemin.stat().st_size > TAILLE_MAX_OCTETS:
        raise ErreurLecture(f"Le fichier « {nom} » dépasse la taille maximale de 10 Mo.")
    extension = chemin.suffix.lower()
    if extension not in FORMATS_ACCEPTES:
        raise ErreurLecture(f"Format « {extension or 'inconnu'} » non pris en charge : utilisez un PDF, un DOCX ou un TXT.")

    try:
        if extension == ".pdf":
            texte = extraire_texte_pdf(chemin)
        elif extension == ".docx":
            texte = lire_docx(chemin)
        else:
            texte = lire_txt(chemin)
    except ErreurLecture:
        raise
    except Exception:
        raise ErreurLecture(f"Le fichier « {nom} » est illisible ou endommagé.")

    if len(texte) >= MIN_CARACTERES:
        return texte
    if extension == ".pdf" and ocr:  # presque pas de texte : peut-être un scan -> OCR
        texte_ocr = nettoyer_texte(ocr_pdf(chemin))
        if len(texte_ocr) > len(texte):
            texte = texte_ocr
    # Un CV court mais lisible (quelques lignes) est analysé quand même : le score sera simplement faible
    if len(texte.split()) >= MIN_MOTS_CV:
        return texte
    if extension == ".pdf":
        raise ErreurLecture(f"CV scanné : qualité insuffisante (« {nom} »). Le texte n'a pas pu être lu ; "
                            "utilisez un PDF contenant du texte sélectionnable.")
    raise ErreurLecture(f"Presque aucun texte trouvé dans « {nom} » : vérifiez le contenu du fichier.")


# ======================================================================
# Offre collée dans l'interface
# ======================================================================

def nettoyer_offre(texte):
    """Retire le HTML (balises, entités), les emojis et les espaces en trop d'une offre collée."""
    texte = re.sub(r"<br\s*/?>|</p>|</li>|</div>|</h\d>", "\n", texte, flags=re.IGNORECASE)
    texte = re.sub(r"<[^>]+>", " ", texte)        # autres balises
    texte = html.unescape(texte)                   # &amp; -> &, &eacute; -> é ...
    return nettoyer_texte(texte)


def verifier_offre(texte):
    """Nettoie l'offre et la refuse avec un message clair si elle est vide ou trop courte."""
    propre = nettoyer_offre(texte or "")
    nb_mots = len(propre.split())
    if nb_mots == 0:
        raise ErreurLecture("L'offre est vide : collez le texte de l'offre d'emploi.")
    if nb_mots < MIN_MOTS_OFFRE:
        raise ErreurLecture(f"L'offre est trop courte ({nb_mots} mots) : collez le texte complet de l'annonce "
                            f"(au moins {MIN_MOTS_OFFRE} mots, avec les missions et les compétences demandées).")
    return propre


# Test : lit tous les CV de data/cvs/ et affiche le début de chacun
if __name__ == "__main__":
    for fichier in sorted(Path("data/cvs").iterdir()):
        print("=" * 60)
        try:
            texte = lire_document(fichier)
            print(f"{fichier.name} ({len(texte)} caractères)")
            print("=" * 60)
            print(texte[:500])
        except ErreurLecture as erreur:
            print(f"{fichier.name} -> {erreur}")
        print()
