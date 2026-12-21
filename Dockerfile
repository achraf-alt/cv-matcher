# Image de l'analyseur de CV : l'application, ses dépendances et le modèle d'embeddings.
# La clé API n'est PAS dans l'image : docker-compose.yml la transmet au démarrage.
FROM python:3.13-slim

# Bibliothèques système utilisées par OpenCV (easyocr) et torch.
# PyMuPDF n'en demande aucune, et libgl1 est inutile avec opencv-python-headless.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# torch en version CPU d'abord : la version par défaut sous Linux ajoute plusieurs Go pour les GPU.
# Garder les mêmes numéros de version que dans requirements.txt.
RUN pip install --no-cache-dir torch==2.15.0 torchvision==0.29.2 \
    --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Modèle d'embeddings téléchargé pendant le build (même appel que dans matching.py)
ENV HF_HOME=/opt/huggingface
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/multilingual-e5-base')"
# Ensuite, le modèle est lu sur place, sans contacter Hugging Face
ENV HF_HUB_OFFLINE=1

# Le code en dernier : le modifier ne relance pas les étapes longues ci-dessus
COPY . .

# 0.0.0.0 : l'interface doit être joignable depuis l'extérieur du conteneur
ENV GRADIO_SERVER_NAME=0.0.0.0
# Affiche les messages du serveur sans attendre
ENV PYTHONUNBUFFERED=1
EXPOSE 7860

CMD ["python", "app.py"]
