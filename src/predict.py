"""Prédiction sur UNE image avec le modèle TFLite (utilisé par l'API).

Le modèle est chargé UNE SEULE FOIS (au premier appel), puis réutilisé :
le recharger à chaque requête rendrait l'API très lente.

Runtime : ai-edge-litert (léger, installé dans Docker). Si indisponible,
on se rabat sur l'interpréteur TFLite inclus dans TensorFlow.
"""

from __future__ import annotations

import hashlib
import json
import threading

import numpy as np
from PIL import Image

from src.config import DOSSIER_MODELS, DOSSIER_REPORTS, PARAMS

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:                                   # repli : runtime inclus dans TensorFlow
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter

FICHIER_TFLITE = DOSSIER_MODELS / "malaria.tflite"
TAILLE = PARAMS["model"]["img_size"]
SEUIL_DECISION = 0.5

_interpreteur = None
_verrou = threading.Lock()      # l'interpréteur n'accepte qu'une image à la fois
_version = None


def version_modele() -> str:
    """Identifiant lisible du modèle servi : type + empreinte du fichier .tflite.
    Si le fichier change, la version change : on sait toujours quel modèle a répondu."""
    global _version
    if _version is None:
        empreinte = hashlib.md5(FICHIER_TFLITE.read_bytes()).hexdigest()[:8]
        fichier_metriques = DOSSIER_REPORTS / "metrics.json"
        type_modele = (json.loads(fichier_metriques.read_text(encoding="utf-8"))["type_modele"]
                       if fichier_metriques.exists() else "modele")
        _version = f"{type_modele}-{empreinte}"
    return _version


def _charger():
    """Charge l'interpréteur TFLite la première fois, puis le réutilise."""
    global _interpreteur
    if _interpreteur is None:
        _interpreteur = Interpreter(model_path=str(FICHIER_TFLITE))
        _interpreteur.allocate_tensors()
    return _interpreteur


def preparer(image: Image.Image) -> np.ndarray:
    """RGB, redimensionnée en TAILLE x TAILLE, pixels 0-255 en float32.
    La normalisation (÷255) est faite DANS le modèle : rien d'autre à faire ici."""
    image = image.convert("RGB").resize((TAILLE, TAILLE), Image.BILINEAR)
    return np.asarray(image, dtype=np.float32)[np.newaxis]        # forme (1, 96, 96, 3)


def predire(image: Image.Image) -> dict:
    """Renvoie {"prediction": "infectee"|"saine", "probabilite_infection": float, "version_modele": str}."""
    entree = preparer(image)
    with _verrou:
        interpreteur = _charger()
        interpreteur.set_tensor(interpreteur.get_input_details()[0]["index"], entree)
        interpreteur.invoke()
        proba = float(interpreteur.get_tensor(interpreteur.get_output_details()[0]["index"]).ravel()[0])
    return {
        "prediction": "infectee" if proba >= SEUIL_DECISION else "saine",
        "probabilite_infection": round(proba, 4),
        "version_modele": version_modele(),
    }


def caracteristiques_image(image: Image.Image) -> dict:
    """4 mesures simples d'une image, enregistrées dans le journal de l'API.
    Le script de surveillance (séance 8) les compare à celles du train pour
    détecter une dérive (ex. nouveau microscope plus sombre ou plus flou)."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    gris = rgb.mean(axis=2)
    # Laplacien : différence entre un pixel et ses 4 voisins. Une image nette a des
    # contours marqués -> valeurs très variables ; une image floue -> variance faible.
    laplacien = (gris[:-2, 1:-1] + gris[2:, 1:-1] + gris[1:-1, :-2] + gris[1:-1, 2:]
                 - 4 * gris[1:-1, 1:-1])
    return {
        "luminosite": round(float(gris.mean()), 3),
        "contraste": round(float(gris.std()), 3),
        "nettete": round(float(laplacien.var()) if laplacien.size else 0.0, 3),
        "ratio_rouge_bleu": round(float(rgb[..., 0].mean() / max(rgb[..., 2].mean(), 1e-6)), 4),
    }
