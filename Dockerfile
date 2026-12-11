# =============================================================
# Image Docker de l'API : elle SERT le modèle, elle ne l'entraîne pas.
# Le modèle copié ici est celui qui a été testé (porte de qualité,
# export TFLite, tests) : « le modèle testé est le modèle déployé ».
# =============================================================

# Base légère : Python 3.12 sur un Debian minimal (~50 Mo).
FROM python:3.12-slim

# Pas de fichiers .pyc, et les messages s'affichent tout de suite dans « docker logs ».
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# 1) Les dépendances D'ABORD : cette couche est gardée en cache par Docker
#    tant que requirements.txt ne change pas (rebuild beaucoup plus rapide).
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2) Puis uniquement ce dont l'API a besoin (pas de données, pas de TensorFlow).
COPY src/ src/
COPY templates/ templates/
COPY params.yaml .
COPY models/malaria.tflite models/malaria.tflite
COPY reports/metrics.json reports/metrics.json

# 3) Sécurité : l'API ne tourne pas en administrateur (root).
RUN useradd --create-home api && mkdir -p logs && chown api logs
USER api

# L'API écoute sur le port 5000 (8080 est occupé côté Windows).
EXPOSE 5000

CMD ["python", "-m", "src.app"]
