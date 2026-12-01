# test_llm.py — Vérifie que la connexion au LLM (via OpenRouter) fonctionne.

import os
import sys

from dotenv import load_dotenv
from openai import OpenAI, APIConnectionError, APIStatusError, AuthenticationError, RateLimitError

# 1) Charger les variables du fichier .env dans l'environnement
load_dotenv()

# 2) Lire la configuration (aucune valeur écrite en dur dans le code)
api_key = os.getenv("LLM_API_KEY")
base_url = os.getenv("LLM_BASE_URL")
model = os.getenv("LLM_MODEL")

# 3) Vérifier que rien ne manque avant d'appeler l'API
if not api_key:
    print("Erreur : la clé LLM_API_KEY est absente du fichier .env.")
    sys.exit(1)
if not base_url or not model:
    print("Erreur : LLM_BASE_URL ou LLM_MODEL est absent du fichier .env.")
    sys.exit(1)

# On affiche le modèle utilisé, jamais la clé
print(f"Modèle utilisé : {model}")

# 4) Créer le client API (il sait où envoyer les requêtes et avec quelle clé)
client = OpenAI(api_key=api_key, base_url=base_url)

# 5) Préparer la conversation : un rôle "system" (consigne) et un rôle "user" (question)
messages = [
    {"role": "system", "content": "Tu es un expert en recrutement."},
    {"role": "user", "content": "Cite 5 compétences clés d'un data scientist junior."},
]

# 6) Envoyer la requête et gérer les erreurs possibles
try:
    reponse = client.chat.completions.create(model=model, messages=messages)
    # Le modèle qui a vraiment répondu (utile avec openrouter/free, qui choisit automatiquement)
    print(f"Modèle qui a répondu : {reponse.model}")
    print("\nRéponse du modèle :\n")
    print(reponse.choices[0].message.content)
except AuthenticationError:
    print("Erreur : clé API invalide ou refusée. Vérifie LLM_API_KEY dans le .env.")
except RateLimitError:
    print("Erreur 429 : limite de requêtes atteinte (quota gratuit OpenRouter). "
          "Réessaie plus tard ou change LLM_MODEL pour le modèle de secours.")
except APIConnectionError:
    print("Erreur réseau : impossible de joindre le serveur. Vérifie ta connexion Internet et LLM_BASE_URL.")
except APIStatusError as e:
    print(f"Erreur de l'API (code {e.status_code}) : {e.message}")
