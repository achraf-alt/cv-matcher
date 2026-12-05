# tests/test_secours.py — Modèles de secours, quota journalier et options refusées, SANS réseau (0 appel LLM).
# On remplace la fonction d'envoi du client OpenAI par une fausse fonction qui simule les réponses du serveur.
import httpx
import pytest
from openai import BadRequestError, InternalServerError, RateLimitError

import llm


def erreur(classe, code, message):
    requete = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    return classe(message, response=httpx.Response(code, request=requete), body=None)


@pytest.fixture
def serveur(monkeypatch):
    """Faux serveur : `reponses[modele]` = liste d'erreurs à lever avant de répondre "OK"."""
    appels, reponses = [], {}

    def fausse_creation(model, **options):
        appels.append((model, sorted(options)))
        file = reponses.get(model, [])
        if file:
            raise file.pop(0)
        return f"réponse de {model}"

    monkeypatch.setattr(llm.client.chat.completions, "create", fausse_creation)
    monkeypatch.setattr(llm.time, "sleep", lambda secondes: None)      # pas d'attente réelle
    monkeypatch.setattr(llm, "MODELE", "principal")
    monkeypatch.setattr(llm, "MODELES_SECOURS", ["secours1", "secours2"])
    monkeypatch.setattr(llm, "OPTIONS_REFUSEES", {})
    return appels, reponses


def test_bascule_sur_le_secours_apres_des_429(serveur):
    appels, reponses = serveur
    reponses["principal"] = [erreur(RateLimitError, 429, "Rate limit exceeded")] * 3
    assert llm.envoyer_requete([], 0) == "réponse de secours1"
    assert [m for m, _ in appels] == ["principal"] * 3 + ["secours1"]     # 1 essai + 2 nouveaux essais, puis secours


def test_bascule_immediate_sur_erreur_serveur(serveur):
    appels, reponses = serveur
    reponses["principal"] = [erreur(InternalServerError, 500, "Internal error")]
    assert llm.envoyer_requete([], 0) == "réponse de secours1"


def test_quota_journalier_arrete_sans_essayer_les_secours(serveur):
    appels, reponses = serveur
    reponses["principal"] = [erreur(RateLimitError, 429, "Rate limit exceeded: free-models-per-day")]
    with pytest.raises(llm.QuotaJournalierAtteint):
        llm.envoyer_requete([], 0)
    assert [m for m, _ in appels] == ["principal"]


def test_option_refusee_retiree_et_memorisee(serveur):
    appels, reponses = serveur
    reponses["principal"] = [erreur(BadRequestError, 400, "response_format is not supported by this model")]
    assert llm.envoyer_requete([], 0, format_json=True) == "réponse de principal"
    assert "response_format" in appels[0][1] and "response_format" not in appels[1][1]
    llm.envoyer_requete([], 0, format_json=True)                       # appel suivant : plus envoyée du tout
    assert "response_format" not in appels[2][1]


def test_tous_les_modeles_indisponibles(serveur):
    appels, reponses = serveur
    for modele in ("principal", "secours1", "secours2"):
        reponses[modele] = [erreur(InternalServerError, 503, "Service unavailable")]
    with pytest.raises(InternalServerError):
        llm.envoyer_requete([], 0)
