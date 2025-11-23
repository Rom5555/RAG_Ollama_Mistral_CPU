# Image légère de Python
FROM python:3.10-slim

# On empêche Python de créer des fichiers .pyc et on force les logs en temps réel
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Installation des dépendances
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copie du code
COPY api.py .

# Création des dossiers pour éviter les erreurs de permission
RUN mkdir -p data storage

# Lancement de l'API
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]