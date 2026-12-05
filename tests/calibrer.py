# tests/calibrer.py — Aide au réglage des seuils de matching.py, sur le jeu de CALIBRAGE uniquement (data/cvs, data/offres).
# Le jeu de TEST (data/test/) n'est jamais lu ici : il sert seulement à vérifier les seuils une fois choisis.
# 0 appel LLM si les documents sont déjà en cache.   Lancer :  python tests/calibrer.py

import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from attendus import DOMAINES_CV, DOMAINES_OFFRES  # noqa: E402
from jeu import CALIBRAGE, charger_cvs, charger_offres  # noqa: E402

import matching  # noqa: E402

cvs = [c for c in charger_cvs(CALIBRAGE[0]) if c["infos"]]
offres = [o for o in charger_offres(CALIBRAGE[1]) if o["infos"]]

# 1) Similarité des profils : bonnes paires (même domaine) contre mauvaises paires
bonnes, mauvaises = [], []
print("\n=== Similarité brute des profils (B = bonne paire) ===")
print(" " * 28 + "".join(f"{o['nom'][6:18]:>13}" for o in offres))
for cv in cvs:
    ligne = f"{cv['nom'][:27]:<28}"
    for of in offres:
        sim = matching.similarite_profils(cv["infos"], of["infos"])
        bonne = DOMAINES_CV[cv["nom"]] == DOMAINES_OFFRES[of["nom"]]
        (bonnes if bonne else mauvaises).append(sim)
        ligne += f"{sim:>12.3f}{'B' if bonne else ' '}"
    print(ligne)
print(f"\nBonnes paires   : min {min(bonnes):.3f} | médiane {statistics.median(bonnes):.3f} | max {max(bonnes):.3f}")
print(f"Mauvaises paires: min {min(mauvaises):.3f} | médiane {statistics.median(mauvaises):.3f} | max {max(mauvaises):.3f}")

# 2) Correspondances "proches" trouvées dans les phrases d'expériences/projets (à juger à la main)
print("\n=== Exigence <-> meilleure phrase d'expérience/projet (score >= 0.80) ===")
for cv in cvs:
    for of in offres:
        exigences = of["infos"].competences_requises + of["infos"].competences_souhaitees or of["infos"].missions
        for r in matching.comparer_exigences(cv["infos"], exigences):
            if r["source"] == "expérience" and r["statut"] != "présente" and r["score"] >= 0.80:
                bonne = "B" if DOMAINES_CV[cv["nom"]] == DOMAINES_OFFRES[of["nom"]] else " "
                print(f"  {r['score']:.3f} {bonne} {r['competence'][:28]:<28} ~ {r['correspondance'][:60]}  [{cv['nom']}]")
