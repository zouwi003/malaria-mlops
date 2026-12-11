"""API web Flask : sert le modèle TFLite.

Routes :
  GET  /         page web d'upload (templates/index.html)
  GET  /health   état du service : {"status": "ok", "modele": ...}
  POST /predict  image (multipart, champ "image") -> prédiction JSON
  GET  /metrics  compteurs depuis le démarrage : total, infectee, saine, erreurs

Chaque prédiction est ajoutée à logs/predictions.csv (utilisé par la surveillance).
Lancement : python -m src.app   puis ouvrir http://localhost:5000
"""

from __future__ import annotations

import csv
import io
import os
import threading
from datetime import datetime
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

from src.config import DOSSIER_LOGS, RACINE
from src.predict import caracteristiques_image, predire, version_modele

TAILLE_MAX_OCTETS = 5 * 1024 * 1024          # 5 Mo
PORT = 5000                                  # le port 8080 est occupé côté Windows
# Chemin du journal modifiable par variable d'environnement (utile pour les tests).
FICHIER_LOG = Path(os.environ.get("FICHIER_LOG_PREDICTIONS", DOSSIER_LOGS / "predictions.csv"))
COLONNES_LOG = ["horodatage", "fichier", "luminosite", "contraste", "nettete",
                "ratio_rouge_bleu", "prediction", "probabilite_infection"]

app = Flask(__name__, template_folder=str(RACINE / "templates"))
# Flask refuse tout seul les requêtes plus grosses (on transforme ensuite l'erreur en 400).
app.config["MAX_CONTENT_LENGTH"] = TAILLE_MAX_OCTETS

# Compteurs en mémoire (remis à zéro au redémarrage). Le verrou évite que deux
# requêtes simultanées modifient les compteurs ou le fichier en même temps.
compteurs = {"total": 0, "infectee": 0, "saine": 0, "erreurs": 0}
verrou = threading.Lock()


def erreur(message: str, code: int = 400):
    """Réponse d'erreur JSON + comptage de l'erreur."""
    with verrou:
        compteurs["erreurs"] += 1
    return jsonify({"erreur": message}), code


def journaliser(nom_fichier: str, caracteristiques: dict, resultat: dict) -> None:
    """Ajoute une ligne à logs/predictions.csv (crée le fichier et l'en-tête si besoin)."""
    FICHIER_LOG.parent.mkdir(parents=True, exist_ok=True)
    nouveau = not FICHIER_LOG.exists()
    ligne = {
        "horodatage": datetime.now().isoformat(timespec="seconds"),
        "fichier": nom_fichier,
        **caracteristiques,
        "prediction": resultat["prediction"],
        "probabilite_infection": resultat["probabilite_infection"],
    }
    with verrou, open(FICHIER_LOG, "a", newline="", encoding="utf-8") as f:
        ecrivain = csv.DictWriter(f, fieldnames=COLONNES_LOG)
        if nouveau:
            ecrivain.writeheader()
        ecrivain.writerow(ligne)


@app.get("/")
def accueil():
    return render_template("index.html")


@app.get("/health")
def sante():
    return jsonify({"status": "ok", "modele": version_modele()})


@app.post("/predict")
def prediction():
    # 1) Un fichier a-t-il été envoyé dans le champ "image" ?
    fichier = request.files.get("image")
    if fichier is None or fichier.filename == "":
        return erreur("Aucun fichier reçu : envoyez une image dans le champ « image ».")

    # 2) Est-ce une image lisible ? (on ne se fie pas à l'extension : on essaie de l'ouvrir)
    contenu = fichier.read()
    if not contenu:
        return erreur("Le fichier est vide.")
    try:
        image = Image.open(io.BytesIO(contenu))
        image.load()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        return erreur("Le fichier n'est pas une image lisible (PNG ou JPEG attendu).")

    # 3) Prédiction + journal + compteurs
    resultat = predire(image)
    journaliser(fichier.filename, caracteristiques_image(image), resultat)
    with verrou:
        compteurs["total"] += 1
        compteurs[resultat["prediction"]] += 1
    return jsonify(resultat)


@app.get("/metrics")
def metriques():
    with verrou:
        return jsonify(dict(compteurs))


@app.errorhandler(RequestEntityTooLarge)
def trop_gros(_e):
    # Flask renvoie normalement 413 ; le cahier des charges demande 400.
    return erreur(f"Fichier trop gros : maximum {TAILLE_MAX_OCTETS // (1024 * 1024)} Mo.")


if __name__ == "__main__":
    print(f"Modèle chargé : {version_modele()}")
    print(f"API démarrée : ouvrez http://localhost:{PORT} dans le navigateur (Ctrl+C pour arrêter)")
    # host="0.0.0.0" : accessible depuis Windows (et plus tard depuis Docker), pas seulement depuis WSL.
    app.run(host="0.0.0.0", port=PORT, debug=False)
