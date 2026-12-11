"""Tests du MODÈLE : porte de qualité, métriques valides, export TFLite fidèle.

Ils lisent les rapports (reports/*.json, suivis par Git) et le modèle TFLite
(models/malaria.tflite, récupéré par « dvc pull » en CI).
"""

import json
import os

import pytest
from PIL import Image

from src.config import DOSSIER_REPORTS, PARAMS, RACINE


@pytest.fixture(scope="module")
def metriques():
    return json.loads((DOSSIER_REPORTS / "metrics.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def export():
    return json.loads((DOSSIER_REPORTS / "export_metrics.json").read_text(encoding="utf-8"))


def test_porte_de_qualite_respectee(metriques):
    """Le modèle versionné doit franchir les seuils de params.yaml."""
    porte = PARAMS["quality_gate"]
    assert metriques["recall"] >= porte["min_recall"], "Rappel insuffisant"
    assert metriques["accuracy"] >= porte["min_accuracy"], "Accuracy insuffisante"


@pytest.mark.parametrize("cle", ["accuracy", "precision", "recall", "f1", "roc_auc"])
def test_metriques_entre_0_et_1(metriques, cle):
    assert 0.0 <= metriques[cle] <= 1.0


def test_matrice_de_confusion_coherente(metriques):
    """VN + FP + FN + VP doit redonner le nombre d'images de test."""
    total = sum(metriques[k] for k in
                ["vrais_negatifs", "faux_positifs", "faux_negatifs", "vrais_positifs"])
    assert total == metriques["n_test"]


def test_perte_tflite_sous_le_seuil(export):
    """La conversion TFLite ne doit pas faire perdre plus que max_accuracy_drop."""
    assert export["perte_accuracy"] <= PARAMS["export"]["max_accuracy_drop"]


# En CI, le .tflite est un mini-modèle (100 images par classe, 2 epochs) :
# il n'a pas à bien classer les exemples. Ce test n'a de sens qu'avec le vrai modèle.
@pytest.mark.skipif(os.environ.get("MODE_CI_MINI") == "1",
                    reason="CI en mode mini : le .tflite n'est pas le vrai modèle")
def test_tflite_reconnait_les_exemples():
    """Le modèle servi par l'API classe correctement les 2 images d'exemple."""
    from src.predict import predire
    assert predire(Image.open(RACINE / "examples/cellule_infectee.png"))["prediction"] == "infectee"
    assert predire(Image.open(RACINE / "examples/cellule_saine.png"))["prediction"] == "saine"
