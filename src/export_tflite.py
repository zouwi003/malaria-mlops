"""Étape 7 du pipeline : convertir le modèle Keras en TFLite (format léger).

Pourquoi ? Le modèle Keras a besoin de TensorFlow (plus de 500 Mo) pour tourner.
Le modèle TFLite tourne avec un petit runtime (ai-edge-litert) : idéal pour
une API dans Docker, ou un PC de terrain dans un centre de santé.

La quantification réduit encore la taille : float16 = chaque poids stocké sur
16 bits au lieu de 32 (2x plus petit). Mais elle peut faire perdre un peu de
précision : on RÉÉVALUE donc le modèle TFLite sur le jeu de test, et on refuse
l'export (code de sortie 1) si l'accuracy baisse de plus de max_accuracy_drop.

Produit : models/malaria.tflite + reports/export_metrics.json
Lancement : python -m src.export_tflite   (ou via : dvc repro export)
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import json
import sys
import tempfile

import numpy as np
import pandas as pd
import tensorflow as tf
from ai_edge_litert.interpreter import Interpreter
from sklearn.metrics import accuracy_score, recall_score

from src.config import (
    DOSSIER_MODELS,
    DOSSIER_PROCESSED,
    DOSSIER_REPORTS,
    PARAMS,
    RACINE,
)
from src.train import SEUIL_DECISION, charger_image, creer_dataset

FICHIER_KERAS = DOSSIER_MODELS / "malaria.keras"
FICHIER_TFLITE = DOSSIER_MODELS / "malaria.tflite"
NB_IMAGES_CALIBRATION = 200       # pour int8 : images servant à mesurer les plages de valeurs


def retirer_augmentation(modele: tf.keras.Model) -> tf.keras.Model:
    """Reconstruit le modèle SANS la couche d'augmentation, avec les mêmes poids.

    L'augmentation (retournements, rotations aléatoires) ne sert qu'à l'entraînement :
    en prédiction, elle ne fait rien. Mais elle contient des opérations aléatoires
    que TFLite ne sait pas convertir (« neither a custom op nor a flex op »).
    Nos modèles sont une simple chaîne de couches : on les rebranche une à une.
    """
    entree = tf.keras.Input(shape=modele.input_shape[1:], name="image")
    x = entree
    for couche in modele.layers[1:]:                 # layers[0] = l'ancienne entrée
        if couche.name != "augmentation":
            x = couche(x)                            # même objet couche = mêmes poids
    return tf.keras.Model(entree, x, name=f"{modele.name}_inference")


def convertir(modele: tf.keras.Model, quantification: str, df_train: pd.DataFrame) -> bytes:
    """Convertit le modèle Keras en TFLite, avec la quantification demandée."""
    modele = retirer_augmentation(modele)
    with tempfile.TemporaryDirectory() as dossier:
        # Keras 3 : on passe par un « SavedModel » (format standard de TensorFlow).
        modele.export(dossier, format="tf_saved_model", verbose=False)
        convertisseur = tf.lite.TFLiteConverter.from_saved_model(dossier)

        convertisseur.optimizations = [tf.lite.Optimize.DEFAULT]
        if quantification == "float16":
            convertisseur.target_spec.supported_types = [tf.float16]
        elif quantification == "int8":
            # int8 a besoin d'exemples réels pour choisir l'échelle de chaque couche.
            echantillon = df_train.sample(n=NB_IMAGES_CALIBRATION,
                                          random_state=PARAMS["data"]["random_state"])

            def donnees_calibration():
                for chemin in echantillon["path"]:
                    image, _ = charger_image(tf.constant(str(RACINE / chemin)), 0.0)
                    yield [tf.expand_dims(image, 0)]

            convertisseur.representative_dataset = donnees_calibration
        else:
            raise ValueError(f"Quantification inconnue : {quantification} (float16 ou int8)")
        return convertisseur.convert()


def predire_tflite(chemin_tflite, df: pd.DataFrame) -> np.ndarray:
    """Probabilités du modèle TFLite, image par image, avec le runtime léger
    (le même que celui de l'API)."""
    interpreteur = Interpreter(model_path=str(chemin_tflite))
    interpreteur.allocate_tensors()
    entree = interpreteur.get_input_details()[0]["index"]
    sortie = interpreteur.get_output_details()[0]["index"]
    probas = []
    # Même lecture d'image que pour le modèle Keras : on mesure UNIQUEMENT l'effet de la conversion.
    for image, _ in creer_dataset(df, melanger=False).unbatch():
        interpreteur.set_tensor(entree, image.numpy()[np.newaxis].astype(np.float32))
        interpreteur.invoke()
        probas.append(float(interpreteur.get_tensor(sortie).ravel()[0]))
    return np.array(probas)


def main() -> int:
    p_export = PARAMS["export"]
    df_test = pd.read_csv(DOSSIER_PROCESSED / "test.csv")
    df_train = pd.read_csv(DOSSIER_PROCESSED / "train.csv")
    y_vrai = df_test["label"].values

    print(f"Chargement de {FICHIER_KERAS.name}...")
    modele = tf.keras.models.load_model(FICHIER_KERAS)

    print(f"Conversion en TFLite (quantification {p_export['quantization']})...")
    FICHIER_TFLITE.write_bytes(convertir(modele, p_export["quantization"], df_train))

    print(f"Évaluation des deux modèles sur le jeu de test ({len(df_test)} images)...")
    proba_keras = modele.predict(creer_dataset(df_test, melanger=False), verbose=0).ravel()
    proba_tflite = predire_tflite(FICHIER_TFLITE, df_test)
    pred_keras = (proba_keras >= SEUIL_DECISION).astype(int)
    pred_tflite = (proba_tflite >= SEUIL_DECISION).astype(int)

    taille_keras = FICHIER_KERAS.stat().st_size / 1e6
    taille_tflite = FICHIER_TFLITE.stat().st_size / 1e6
    acc_keras = accuracy_score(y_vrai, pred_keras)
    acc_tflite = accuracy_score(y_vrai, pred_tflite)
    perte = acc_keras - acc_tflite

    rapport = {
        "quantification": p_export["quantization"],
        "taille_keras_mo": round(taille_keras, 3),
        "taille_tflite_mo": round(taille_tflite, 3),
        "reduction_taille": round(1 - taille_tflite / taille_keras, 4),
        "accuracy_keras": round(float(acc_keras), 4),
        "accuracy_tflite": round(float(acc_tflite), 4),
        "recall_keras": round(float(recall_score(y_vrai, pred_keras)), 4),
        "recall_tflite": round(float(recall_score(y_vrai, pred_tflite)), 4),
        "perte_accuracy": round(float(perte), 4),
        # Part des images où les deux modèles donnent la même réponse.
        "accord_keras_tflite": round(float((pred_keras == pred_tflite).mean()), 4),
        "ecart_proba_max": round(float(np.abs(proba_keras - proba_tflite).max()), 4),
        "n_test": len(df_test),
    }
    DOSSIER_REPORTS.mkdir(parents=True, exist_ok=True)
    (DOSSIER_REPORTS / "export_metrics.json").write_text(
        json.dumps(rapport, indent=2, ensure_ascii=False), encoding="utf-8")

    r = rapport
    print("\n==================== EXPORT TFLITE ====================")
    print(f"{'':<22}{'Keras':>10}{'TFLite':>10}")
    print(f"{'Taille (Mo)':<22}{r['taille_keras_mo']:>10.3f}{r['taille_tflite_mo']:>10.3f}"
          f"   ({r['reduction_taille']:.0%} plus petit)")
    print(f"{'Accuracy (test)':<22}{r['accuracy_keras']:>10.4f}{r['accuracy_tflite']:>10.4f}")
    print(f"{'Recall (test)':<22}{r['recall_keras']:>10.4f}{r['recall_tflite']:>10.4f}")
    print(f"Même prédiction sur {r['accord_keras_tflite']:.2%} des images "
          f"(écart de probabilité max : {r['ecart_proba_max']})")
    print(f"Perte d'accuracy : {perte:+.4f} (maximum autorisé : {p_export['max_accuracy_drop']})")

    if perte > p_export["max_accuracy_drop"]:
        print("EXPORT REFUSÉ : la conversion fait perdre trop de précision.")
        return 1
    print("EXPORT OK : le modèle TFLite peut remplacer le modèle Keras.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
